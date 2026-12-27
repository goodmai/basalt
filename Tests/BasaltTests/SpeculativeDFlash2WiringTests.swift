import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

private final class ConfidenceWrappingDrafter: Module, StatefulMTPDrafterModel, ConfidenceMTPDrafterModel {
    let inner: any StatefulMTPDrafterModel
    let stepConfidences: [Float]

    init(_ inner: any StatefulMTPDrafterModel, stepConfidences: [Float]) {
        self.inner = inner
        self.stepConfidences = stepConfidences
        super.init()
    }

    var maximumBlockSize: Int? { inner.maximumBlockSize }
    var requiresSharedTargetKV: Bool { inner.requiresSharedTargetKV }
    var requiresPromptPrefill: Bool { inner.requiresPromptPrefill }
    var requiresGreedySampling: Bool { inner.requiresGreedySampling }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { inner.sanitize(weights: weights) }
    func makeState(parameters: GenerateParameters?) -> MTPDrafterState { inner.makeState(parameters: parameters) }

    func prepareDrafterState(
        target: any LanguageModel,
        input: MTPPrefillInput,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        inner.prepareDrafterState(target: target, input: input, state: &state, sampler: sampler)
    }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, sampler: any LogitSampler) -> MLXArray {
        inner.draftBlock(target: target, input: input, sampler: sampler)
    }

    func draftBlock(
        target: any LanguageModel,
        input: MTPDraftInput,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) -> MLXArray {
        inner.draftBlock(target: target, input: input, state: &state, sampler: sampler)
    }

    func commitDrafterState(
        target: any LanguageModel,
        input: MTPCommitInput,
        state: inout MTPDrafterState,
        sampler: any LogitSampler
    ) {
        inner.commitDrafterState(target: target, input: input, state: &state, sampler: sampler)
    }

    func draftBlockWithConfidence(
        target: any LanguageModel,
        input: MTPDraftInput,
        state: inout MTPDrafterState?,
        sampler: any LogitSampler
    ) -> (tokens: MLXArray, confidences: [Float]) {
        let tokens: MLXArray
        if var current = state {
            tokens = inner.draftBlock(target: target, input: input, state: &current, sampler: sampler)
            state = current
        } else {
            tokens = inner.draftBlock(target: target, input: input, sampler: sampler)
        }
        return (tokens, stepConfidences)
    }
}

@Suite("Wave 31 A3: BF16 DFlash2 Metal Attention, draft-conf/roundMs Wiring & SmallM T=2..4 (#1777)", .serialized)
struct SpeculativeDFlash2WiringTests {
    @Test("BF16 DFlashAttention ring path activates Metal windowedAttentionDual and matches SDPA reference",
          arguments: [false, true])
    func bf16WindowedAttentionDualParity(causal: Bool) throws {
        var cfg = DFlash2Config(
            hiddenSize: 64,
            numHiddenLayers: 2,
            numAttentionHeads: 4,
            blockSize: 4,
            maskTokenId: 0,
            targetLayerIds: [0, 1]
        )
        cfg.numKeyValueHeads = 2
        cfg.attentionWindow = 8
        cfg.ringSize = 12
        cfg.causalWithinBlock = causal
        let drafter = DFlash2DraftModel(cfg)
        drafter.update(parameters: drafter.parameters().mapValues { $0.asType(.bfloat16) })
        drafter.train(false)
        eval(drafter)

        let ring = drafter.makeRingCache()
        let aux = MLXRandom.normal([1, 10, 128], key: MLXRandom.key(causal ? 3102 : 3101)).asType(.bfloat16) * Float(0.2)
        drafter.ingestContext(auxHidden: aux[0..., 0 ..< 6, 0...], startPos: 0, ringCache: ring)
        drafter.ingestContext(auxHidden: aux[0..., 6 ..< 10, 0...], startPos: 6, ringCache: ring)

        let attn = drafter.layers[0].attention
        let q = MLXRandom.normal([1, 4, 4, 16], key: MLXRandom.key(3103)).asType(.bfloat16)
        let kBlk = MLXRandom.normal([1, 2, 4, 16], key: MLXRandom.key(3104)).asType(.bfloat16)
        let vBlk = MLXRandom.normal([1, 2, 4, 16], key: MLXRandom.key(3105)).asType(.bfloat16)
        #expect(attn.usesMetalRingAttention(q: q, useMetalAttention: true))

        let metalOut = attn.attendWithRing(DFlashAttention.RingAttendInputs(
            q: q, kBlk: kBlk, vBlk: vBlk, ringCache: ring, layerIndex: 0,
            queryOffset: 10, outDType: .bfloat16, useMetalAttention: true, sharedMask: nil
        ))
        let sdpaOut = attn.attendWithRing(DFlashAttention.RingAttendInputs(
            q: q, kBlk: kBlk, vBlk: vBlk, ringCache: ring, layerIndex: 0,
            queryOffset: 10, outDType: .bfloat16, useMetalAttention: false, sharedMask: nil
        ))
        eval(metalOut, sdpaOut)
        #expect(metalOut.dtype == .bfloat16)
        #expect(metalOut.shape == sdpaOut.shape)
        let attnDiff = abs(metalOut.asType(.float32) - sdpaOut.asType(.float32)).max().item(Float.self)
        #expect(attnDiff < 2e-2)

        let io = Qwen4SharedTargetIO(
            embed: { tokens in MLXRandom.normal(tokens.shape + [64], key: MLXRandom.key(3106)).asType(.bfloat16) * Float(0.15) },
            project: { hidden in MLX.zeros([hidden.dim(0), hidden.dim(1), 32], dtype: .bfloat16) }
        )
        let anchor = MLXArray([Int32(3)]).reshaped(1, 1)
        let incMetal = drafter.encodeDraftHiddenIncremental(
            anchorTokens: anchor, ringCache: ring, targetIO: io, queryOffset: 10, draftCount: 3, useMetalAttention: true
        )
        let incSDPA = drafter.encodeDraftHiddenIncremental(
            anchorTokens: anchor, ringCache: ring, targetIO: io, queryOffset: 10, draftCount: 3, useMetalAttention: false
        )
        eval(incMetal, incSDPA)
        let modelDiff = abs(incMetal.asType(.float32) - incSDPA.asType(.float32)).max().item(Float.self)
        #expect(modelDiff < 5e-2)
    }

    @Test("DFlash2MMALinear matches stock QuantizedLinear across M = 1...8 and prepared per-width plans match eager encodeDraftHidden")
    func dflash2MMALinearAndPerWidthPlansParity() throws {
        let rows = 32
        let cols = 64
        let rawBytes = Data(Self.deterministicQ4Bytes(rows: rows, cols: cols))
        let affine = DFlash2PackLoader.convertQ4_0ToAffine4Bit(slice: rawBytes, rows: rows, cols: cols, scaleDType: .bfloat16)
        let stock = QuantizedLinear(
            weight: affine.weight, bias: nil, scales: affine.scales, biases: affine.biases,
            groupSize: 32, bits: 4, mode: .affine
        )
        let fragment = try DFlash2FragmentRepacker.repackQ4_0(rawBytes, rows: rows, k: cols)
        let mma = DFlash2MMALinear(replacing: stock, fragment: fragment)
        #expect(mma.hasActiveFragment)

        for m in [1, 2, 4, 8] {
            let x = MLXRandom.normal([1, m, cols], key: MLXRandom.key(UInt64(3120 + m))).asType(.bfloat16)
            let actual = mma(x)
            let expected = stock(x)
            eval(actual, expected)
            #expect(actual.dtype == .bfloat16)
            #expect(actual.shape == expected.shape)
            let diff = abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
            #expect(diff < 2e-2)
        }
        try mma.update(parameters: ModuleParameters.unflattened([("scales", affine.scales)]), verify: .noUnusedKeys)
        #expect(!mma.hasActiveFragment)

        var cfg = DFlash2Config(hiddenSize: 64, numHiddenLayers: 1, numAttentionHeads: 4, blockSize: 4, maskTokenId: 0, targetLayerIds: [0])
        cfg.causalWithinBlock = true
        let drafter = DFlash2DraftModel(cfg)
        drafter.train(false)
        eval(drafter)
        let io = Qwen4SharedTargetIO(
            embed: { tokens in MLXRandom.normal(tokens.shape + [64], key: MLXRandom.key(3130)).asType(.float32) * Float(0.1) },
            project: { hidden in MLX.zeros([hidden.dim(0), hidden.dim(1), 32]) }
        )
        let anchor = MLXArray([Int32(2)]).reshaped(1, 1)
        let aux = MLXRandom.normal([1, 3, 64], key: MLXRandom.key(3131)).asType(.float32) * Float(0.1)
        let eager = drafter.encodeDraftHidden(anchorTokens: anchor, auxHidden: aux, targetIO: io, queryOffset: 0, draftCount: 4)
        drafter.preparePerWidthPlans(widths: 1 ... 4, targetIO: io)
        let planned = drafter.encodeDraftHidden(anchorTokens: anchor, auxHidden: aux, targetIO: io, queryOffset: 0, draftCount: 4)
        eval(eager, planned)
        #expect(abs(eager - planned).max().item(Float.self) < 1e-4)
    }
}

extension SpeculativeDFlash2WiringTests {
    @Test("EngineConfiguration.mtpDraftMinP trims low-confidence draft tails while preserving high-confidence prefixes and exact greedy parity")
    func mtpDraftMinPConfidenceCutoffAndIteratorParity() throws {
        var cfg = EngineConfiguration()
        cfg.mtpDraftMinP = 0.5
        let policy = MTPDraftConfidencePolicy(configuration: cfg)
        #expect(policy.isEnabled)
        #expect(policy.trimTokens([10, 20, 30, 40], stepProbabilities: [0.95, 0.90, 0.15, 0.99]) == [10, 20])
        #expect(policy.trimTokens([10, 20, 30], stepProbabilities: [0.95, 0.95, 0.95]) == [10, 20, 30])
        #expect(policy.trimTokens([10, 20, 30], stepProbabilities: [0.70, 0.70, 0.70]) == [10])
        #expect(MTPDraftConfidencePolicy(minConfidence: 0.5, cumulative: false).trimTokens([10, 20, 30], stepProbabilities: [0.70, 0.70, 0.70]) == [10, 20, 30])

        let sharpRow: [Float] = [8.0, 0.0, 0.0, 0.0]
        let flatRow: [Float] = [0.1, 0.0, 0.0, 0.0]
        let logits = MLXArray(sharpRow + sharpRow + flatRow + flatRow, [1, 4, 4])
        let trimmedProposal = policy.trimProposal(DFlashProposal(tokens: [0, 0, 0, 0], logits: logits))
        #expect(trimmedProposal.tokens.count == 2)
        #expect(trimmedProposal.logits.shape == [1, 2, 4])

        let target = try #require(try TinyModel.make(.aliceAI) as? AliceAIModel)
        let baseDrafter = withRandomState(MLXRandom.RandomState(seed: 9824)) { AliceAIMTPDraftModel(target.configuration) }
        eval(target.parameters(), baseDrafter.parameters())
        let prompt: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21]
        let chunkedCheck = MTPChunkedPrefill.run(
            input: LMInput(tokens: MLXArray(prompt)),
            model: target,
            cache: try target.newCache(parameters: nil),
            chunkSize: 4
        )
        #expect(chunkedCheck.chunkCount == 2)
        #expect(chunkedCheck.hiddenStates?.dim(1) == prompt.count)

        let plainIter = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            model: target,
            parameters: GenerateParameters(maxTokens: 10, temperature: 0)
        )
        let expected = Array(plainIter)
        let wrapped = ConfidenceWrappingDrafter(baseDrafter, stepConfidences: [0.95, 0.90, 0.05])
        var specIter = try ConfidenceMTPSpeculativeIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            mainModel: target,
            drafter: wrapped,
            parameters: GenerateParameters(maxTokens: 10, temperature: 0),
            options: ConfidenceMTPOptions(blockSize: 4, confidencePolicy: policy, prefillChunkSize: 8)
        )
        var actual: [Int] = []
        while let tok = specIter.next() { actual.append(tok) }
        #expect(actual == expected)
        #expect(specIter.trimmedDraftCount > 0)
        #expect(specIter.passthroughReason == nil)
    }

    @Test("PromptLookupTokenIterator records real positive roundMs into SpeculativeCostPolicy and TrigramSuffixIndex matches linear scan identically")
    func promptLookupRoundMsAndSuffixIndexParity() throws {
        let histories: [([Int], Int, Int)] = [
            ([1, 2, 3, 4, 5, 6, 7], 8, 3),
            ([1, 2, 3, 4, 5, 6, 1, 2, 3], 8, 3),
            ([8, 9, 1, 2, 3, 40, 0, 7, 1, 2, 3, 50, 0, 8, 9, 1, 2, 3], 1, 3),
            ([1, 2, 3, 40, 1, 2, 3, 50, 1, 2, 3], 1, 3),
            ([5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7], 4, 3),
            (Array(repeating: [11, 12, 13, 14, 15, 16, 17, 18, 19, 20], count: 6).flatMap { $0 } + [11, 12, 13, 14], 16, 3),
            (Array(repeating: [11, 12, 13, 14, 15, 16, 17, 18, 19, 20], count: 6).flatMap { $0 } + [11, 12, 13, 14], 10, 4),
        ]
        for (history, limit, minN) in histories {
            var idx = TrigramSuffixIndex(minMatch: minN, maxMatch: 5, capacityTokens: max(history.count * 2, 64))
            idx.append(history)
            let fast = PromptLookupTokenIterator.draftIndexed(history: history, index: &idx, limit: limit, minNGram: minN)
            let ref = PromptLookupTokenIterator.draft(after: history, limit: limit, minNGram: minN)
            #expect(fast == ref)
        }

        let model = try TinyModel.make(.qwen3)
        let unit = (0 ..< 10).map { 1 + ($0 * 37 + 265) % 250 }
        let prompt = Array(repeating: unit, count: 6).flatMap { $0 } + Array(unit.prefix(4))
        let plain = Array(try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            model: model,
            parameters: GenerateParameters(maxTokens: 32, temperature: 0)
        ))
        var iterator = try PromptLookupTokenIterator(
            prompt: PromptLookupTokenIterator.Prompt(
                input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
                history: prompt
            ),
            model: model,
            cache: try model.newCache(parameters: nil),
            decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: 32),
            lookup: LookupOptions(speculative: true, draftConditions: .nominal, lookupChain: true)
        )
        var actual: [Int] = []
        while let tok = iterator.next() { actual.append(tok) }
        #expect(actual == plain)
        #expect(iterator.lastRoundMs > 0.0)
        let policy = try #require(iterator.backoffs.costPolicy)
        #expect(policy.rounds > 0)
        #expect(!policy.costTableText().isEmpty)
    }
}

extension SpeculativeDFlash2WiringTests {
    @Test("SmallMQuantizedLinear matches stock QuantizedLinear for M = 2, 3, 4, 5, 8 across group sizes and dtypes (#228)",
          arguments: [2, 3, 4, 5, 8], [32, 64, 128])
    func smallMVerifyWindowParity(rows: Int, groupSize: Int) {
        #expect(SmallMQuantizedMatmul.rows == VerifyGemmKernel.rowRange)
        for dtype in [DType.bfloat16, .float16, .float32] {
            let key = MLXRandom.key(UInt64(rows * 97 + groupSize * 13))
            let dense = MLXRandom.normal([64, 512], scale: 0.02, key: key).asType(dtype)
            let bias = MLXRandom.normal([64], key: key).asType(dtype)
            let stock = QuantizedLinear(weight: dense, bias: bias, groupSize: groupSize, bits: 4)
            eval(stock)
            let smallM = SmallMQuantizedLinear(replacing: stock)
            let x = MLXRandom.normal([1, rows, 512], key: MLXRandom.key(UInt64(rows + 500))).asType(dtype)

            #expect(SmallMQuantizedMatmul.handles(x, layer: smallM))
            let actual = smallM(x)
            let expected = stock(x)
            eval(actual, expected)
            #expect(actual.shape == [1, rows, 64] && actual.dtype == dtype)
            let refF32 = expected.asType(.float32)
            let maxDiff = abs(actual.asType(.float32) - refF32).max().item(Float.self)
            let maxRef = Swift.max(abs(refF32).max().item(Float.self), Float(1e-6))
            let relErr = maxDiff / maxRef
            let tol: Float = dtype == .bfloat16 ? 1e-2 : (dtype == .float16 ? 2e-3 : 1e-4)
            #expect(relErr < tol)
        }
    }

    @Test("SmallMQuantizedEmbedding handles T = 2, 3, 4 verify windows with greedy parity against stock QuantizedEmbedding",
          arguments: [2, 3, 4])
    func smallMEmbeddingVerifyWindowParity(rows: Int) {
        let raw = QuantizedEmbedding(embeddingCount: 128, dimensions: 128, groupSize: 64, bits: 4)
        let base = QuantizedEmbedding(
            weight: raw.weight,
            scales: raw.scales.asType(.bfloat16),
            biases: raw.biases?.asType(.bfloat16),
            groupSize: raw.groupSize,
            bits: raw.bits,
            mode: raw.mode
        )
        let wrapped = SmallMQuantizedEmbedding(replacing: base)
        let x = MLXRandom.normal([1, rows, 128], key: MLXRandom.key(UInt64(3190 + rows))).asType(.bfloat16)
        let actual = wrapped.asLinear(x)
        let expected = base.asLinear(x)
        eval(actual, expected)
        #expect(abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self) < 0.1)
        #expect(argMax(actual, axis: -1).asArray(Int.self) == argMax(expected, axis: -1).asArray(Int.self))
    }

    private static func deterministicQ4Bytes(rows: Int, cols: Int) -> [UInt8] {
        let blocksPerRow = cols / 32
        var bytes = [UInt8](repeating: 0, count: rows * blocksPerRow * 18)
        let scaleBits = Float16(0.125).bitPattern
        for r in 0 ..< rows {
            for b in 0 ..< blocksPerRow {
                let off = (r * blocksPerRow + b) * 18
                bytes[off] = UInt8(scaleBits & 0xFF)
                bytes[off + 1] = UInt8(scaleBits >> 8)
                for j in 0 ..< 16 {
                    bytes[off + 2 + j] = UInt8(((r * 11 + b * 7 + j * 5) & 0x0F) | (((r * 3 + j * 9) & 0x0F) << 4))
                }
            }
        }
        return bytes
    }
}
