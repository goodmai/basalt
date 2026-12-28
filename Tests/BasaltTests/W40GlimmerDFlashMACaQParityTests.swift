import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

private struct MACaQ3GlimmerOptions {
    var dtype: DType
    var quantizeHeadBits: Int? = 6
    var useQ3Kernel: Bool = false
    var withRowScale: Bool = false
}

private enum W40GlimmerMACaQFixture {
    static func makeTinyGlimmerMACaQ3(_ options: MACaQ3GlimmerOptions) throws -> MuseGlimmerTextModel {
        let vlm = try #require(try TinyModel.make(.museGlimmer) as? MuseGlimmerVLM)
        let model = vlm.languageModel
        try quantizeTextModelToMACaQ3(model, options: options)
        return model
    }

    static func make30BScaleMACaQ3(_ options: MACaQ3GlimmerOptions) throws -> MuseGlimmerTextModel {
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        try quantizeTextModelToMACaQ3(model, options: options)
        return model
    }

    static func quantizeTextModelToMACaQ3(
        _ model: MuseGlimmerTextModel,
        options: MACaQ3GlimmerOptions
    ) throws {
        let castParams = model.parameters().mapValues {
            $0.dtype.isFloatingPoint ? $0.asType(options.dtype) : $0
        }
        try model.update(parameters: castParams, verify: [.all])

        var updates: [(String, Module)] = []
        for (idx, layer) in model.model.layers.enumerated() {
            let prefix = "model.layers.\(idx)"
            let qkvPre = deterministicScale(width: layer.selfAttention.queryProj.shape.1, seed: idx * 17 + 3, dtype: options.dtype)
            let attnLayers: [(String, Linear, Bool)] = [
                ("\(prefix).self_attn.q_proj", layer.selfAttention.queryProj, options.withRowScale),
                ("\(prefix).self_attn.k_proj", layer.selfAttention.keyProj, false),
                ("\(prefix).self_attn.v_proj", layer.selfAttention.valueProj, false),
                ("\(prefix).self_attn.gate_proj", layer.selfAttention.gateProj, false),
            ]
            for (path, linear, addRowScale) in attnLayers {
                updates.append((path, makeMACaQ3Linear(from: linear, preScale: qkvPre, options: options, addRowScale: addRowScale, seed: idx + 1)))
            }
            let oPre = deterministicScale(width: layer.selfAttention.outputProj.shape.1, seed: idx * 17 + 7, dtype: options.dtype)
            updates.append(("\(prefix).self_attn.o_proj", makeMACaQ3Linear(
                from: layer.selfAttention.outputProj, preScale: oPre, options: options, addRowScale: options.withRowScale, seed: idx + 2
            )))
            let mlpPre = deterministicScale(width: layer.mlp.gateProj.shape.1, seed: idx * 17 + 11, dtype: options.dtype)
            updates.append(("\(prefix).mlp.gate_proj", makeMACaQ3Linear(
                from: layer.mlp.gateProj, preScale: mlpPre, options: options, addRowScale: false, seed: idx + 3
            )))
            updates.append(("\(prefix).mlp.up_proj", makeMACaQ3Linear(
                from: layer.mlp.upProj, preScale: mlpPre, options: options, addRowScale: false, seed: idx + 4
            )))
            let downPre = deterministicScale(width: layer.mlp.downProj.shape.1, seed: idx * 17 + 13, dtype: options.dtype)
            updates.append(("\(prefix).mlp.down_proj", makeMACaQ3Linear(
                from: layer.mlp.downProj, preScale: downPre, options: options, addRowScale: options.withRowScale, seed: idx + 5
            )))
        }
        if let headBits = options.quantizeHeadBits, let head = model.lmHead {
            let (wq, sc, bi) = MLX.quantized(head.weight.asType(options.dtype), groupSize: 64, bits: headBits, mode: .affine)
            let qHead = QuantizedLinear(
                weight: wq, bias: head.bias, scales: sc, biases: bi, groupSize: 64, bits: headBits, mode: .affine
            )
            qHead.freeze()
            qHead.train(false)
            updates.append(("lm_head", qHead))
        }
        try model.update(modules: ModuleChildren.unflattened(updates), verify: .noUnusedKeys)
        model.train(false)
        try #require(!model.training)
        try #require(model.model.layers.allSatisfy { !$0.training && !$0.selfAttention.training && !$0.mlp.training })
        try model.prepare()
        eval(model)
    }

    static func makeMACaQ3Linear(
        from linear: Linear,
        preScale: MLXArray,
        options: MACaQ3GlimmerOptions,
        addRowScale: Bool,
        seed: Int
    ) -> MACaQQuantizedLinear {
        let rotated = MACaQMath.rotateBlocks(
            linear.weight.asType(.float32) / preScale.asType(.float32).expandedDimensions(axis: 0),
            blockSize: 64
        )
        let (wq, sc, bi) = MLX.quantized(rotated.asType(options.dtype), groupSize: 64, bits: 3, mode: .affine)
        let packed = MACaQPackedWeights(weight: wq, scales: sc, biases: bi)
        var spec = MACaQLayerSpec(bits: 3, groupSize: 64, mode: .affine, hadamardBlock: 64)
        spec.hasBias = linear.bias != nil
        spec.scaleDType = "\(sc.dtype)"
        let rowScale = addRowScale
            ? deterministicScale(width: linear.shape.0, seed: seed * 29 + 5, dtype: options.dtype)
            : nil
        let layer = MACaQQuantizedLinear(
            packed: packed, bias: linear.bias, preScale: preScale, spec: spec, rowScale: rowScale, activationMode: .fp16
        )
        layer.useQ3Kernel = options.useQ3Kernel
        layer.train(false)
        return layer
    }

    static func deterministicScale(width: Int, seed: Int, dtype: DType) -> MLXArray {
        let vals = (0 ..< width).map { Float(0.75 + Double(($0 * 5 + seed) % 9) * 0.05) }
        return MLXArray(vals, [width]).asType(dtype)
    }

    static func makeDeterministicDraft(
        hiddenSize: Int,
        dtype: DType,
        blockSize: Int,
        tapStyle: DFlashTapStyle = .blockInput
    ) throws -> DFlash2DraftModel {
        var cfg = DFlash2Config(
            hiddenSize: hiddenSize,
            numHiddenLayers: 1,
            numAttentionHeads: 4,
            blockSize: blockSize,
            maskTokenId: 1,
            targetLayerIds: [0, 2]
        )
        cfg.targetHiddenSize = hiddenSize
        cfg.numKeyValueHeads = 2
        cfg.intermediateSize = hiddenSize * 2
        cfg.headDimOverride = hiddenSize == 64 ? 32 : 64
        cfg.tapStyle = tapStyle
        cfg.attentionWindow = 32
        cfg.ringSize = 48
        let draft = withRandomState(MLXRandom.RandomState(seed: 1780)) { DFlash2DraftModel(cfg) }
        let castParams = draft.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(dtype) : $0 }
        try draft.update(parameters: castParams, verify: [.all])
        draft.train(false)
        draft.setDraftCap(max(7, blockSize))
        eval(draft)
        return draft
    }

    static func plainGreedyTokens(
        _ model: any LanguageModel,
        prompt: [Int32],
        maxTokens: Int,
        lastRowPrefill: Bool = false
    ) throws -> [Int] {
        var params = GenerateParameters(maxTokens: maxTokens, temperature: 0)
        params.prefill.lastRowLogitsOnly = lastRowPrefill
        var iter = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: params)
        var out: [Int] = []
        while let tok = iter.next() { out.append(tok) }
        return out
    }

    static func manualLayerOutputs(_ model: MuseGlimmerTextModel, tokens: MLXArray) -> [MLXArray] {
        var h = model.model.embedNorm(model.model.embedTokens(tokens))
        let seqLen = h.dim(1)
        let fullMask = makeAttentionMask(n: seqLen, cache: nil, windowSize: nil)
        let slidingMask = makeAttentionMask(n: seqLen, cache: nil, windowSize: model.configuration.slidingWindow)
        return model.model.layers.map { layer in
            h = layer(h, mask: layer.isSliding ? slidingMask : fullMask, cache: nil)
            return h
        }
    }

    static func manualCompiledLayerOutputs(_ model: MuseGlimmerTextModel, tokens: MLXArray) throws -> [MLXArray] {
        var h = model.model.embedNorm(model.model.embedTokens(tokens))
        let (batch, seqLen, caches) = (h.dim(0), h.dim(1), try model.newCache(parameters: nil))
        let useCompiled = Device.defaultDevice() == .gpu && !model.training
        let fullMask = makeAttentionMask(n: seqLen, cache: model.model.layers.firstIndex { !$0.isSliding }.map { caches[$0] }, windowSize: nil)
        let slidingMask: MLXFast.ScaledDotProductAttentionMaskMode = model.model.layers.firstIndex { $0.isSliding }.map {
            makeAttentionMask(n: seqLen, cache: caches[$0], windowSize: model.configuration.slidingWindow)
        } ?? .none
        return model.model.layers.enumerated().map { idx, layer in
            let pos = MuseGlimmerTextAttention.resolvePositions(batch: batch, length: seqLen, ropeOffset: caches[idx].ropeOffset)
            let ctx = MuseGlimmerLayerStepContext(
                mask: layer.isSliding ? slidingMask : fullMask, cache: caches[idx], positions: pos,
                probe: nil, useCompiled: useCompiled, standardCausalMask: true
            )
            h = layer.forward(h, context: ctx)
            return h
        }
    }
}

private final class W40ScriptedGlimmerDrafter: Module, MTPDrafterModel {
    enum Mode { case exact, partialFirst, allWrong }

    let continuation: [Int]
    let promptLength: Int
    let mode: Mode
    let maximumBlockSize: Int?
    let requiresSharedTargetKV = false
    let requiresPromptPrefill = false
    let requiresGreedySampling = false

    init(continuation: [Int], promptLength: Int, mode: Mode, maxBlockSize: Int = 8) {
        (self.continuation, self.promptLength, self.mode, self.maximumBlockSize) =
            (continuation, promptLength, mode, maxBlockSize)
        super.init()
    }

    func draftBlock(target _: any LanguageModel, input: MTPDraftInput, sampler _: any LogitSampler) -> MLXArray {
        let count = max(1, input.blockSize - 1)
        let start = input.queryOffset - promptLength + 1
        var ids: [Int32] = []
        ids.reserveCapacity(count)
        for offset in 0 ..< count {
            let idx = start + offset
            let truth = continuation.indices.contains(idx) ? continuation[idx] : 0
            let wrong = (truth + 19) % 256
            let chosen = switch mode {
            case .exact: truth
            case .partialFirst: offset == 0 ? truth : wrong
            case .allWrong: wrong
            }
            ids.append(Int32(chosen))
        }
        return MLXArray(ids).reshaped(1, count).asType(input.lastToken.dtype)
    }
}

private final class W40GlimmerRunnerTargetAdapter: DFlashTargetModel {
    let model: MuseGlimmerTextModel

    init(_ model: MuseGlimmerTextModel) { self.model = model }

    func newCache() throws -> [any KVCache] { try model.newCache(parameters: nil) }

    func forwardWithHidden(tokens: MLXArray, cache: [any KVCache]?) -> (logits: MLXArray, hiddenStates: MLXArray) {
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let out = model(LMInput.Text(tokens: tokens), cache: cache, state: state)
        let fallback = MLXArray.zeros([tokens.dim(0), tokens.dim(1), 1], dtype: out.logits.dtype)
        return (out.logits, out.state?[mtpLastHiddenStatesKey] ?? fallback)
    }

    func trimCache(_ cache: [any KVCache], count: Int) {
        for entry in cache { _ = entry.trim(count) }
    }
}

@Suite("Wave 40 Muse-Glimmer MACaQ 3-bit and DFlash-2 greedy parity (#1780)", .serialized)
struct W40GlimmerDFlashMACaQParityTests {
    @Test("MuseGlimmerParityAffineKernel matches stock quantizedMM and dense matmul with 0.0 bit-identity across M=1..16 (#228)")
    func parityAffineAndDenseKernelBitExactAcrossBatchRows() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let configs: [(bits: Int, groupSize: Int, k: Int, n: Int, dtype: DType)] = [
            (3, 64, 64, 37, .float16),
            (3, 64, 640, 128, .bfloat16),
            (3, 32, 128, 64, .float32),
            (3, 128, 256, 48, .bfloat16),
            (4, 64, 128, 64, .bfloat16),
            (6, 64, 128, 96, .bfloat16),
            (6, 64, 256, 37, .float16),
            (8, 64, 128, 64, .float32),
        ]
        for cfg in configs {
            let wRaw = MLXArray(
                (0 ..< (cfg.n * cfg.k)).map { Float((($0 * 7 + cfg.bits * 13) % 29) - 14) * 0.03 },
                [cfg.n, cfg.k]
            ).asType(cfg.dtype)
            let (wq, sc, bi) = MLX.quantized(wRaw, groupSize: cfg.groupSize, bits: cfg.bits, mode: .affine)
            let biases = try #require(bi)
            let x16 = MLXArray(
                (0 ..< (16 * cfg.k)).map { Float((($0 * 11 + cfg.groupSize) % 31) - 15) * 0.04 },
                [1, 16, cfg.k]
            ).asType(cfg.dtype)
            var singleRows: [MLXArray] = []
            for row in 0 ..< 16 {
                let single = try #require(MuseGlimmerParityAffineKernel.matmulIfEligible(
                    x16[0..., row ..< (row + 1), 0...], weight: wq, scales: sc, biases: biases,
                    bits: cfg.bits, groupSize: cfg.groupSize
                ))
                singleRows.append(single)
            }
            let expected16 = concatenated(singleRows, axis: 1)
            for m in [2, 3, 4, 8, 9, 12, 16] {
                let got = try #require(MuseGlimmerParityAffineKernel.matmulIfEligible(
                    x16[0..., 0 ..< m, 0...], weight: wq, scales: sc, biases: biases,
                    bits: cfg.bits, groupSize: cfg.groupSize
                ))
                let refSlice = expected16[0..., 0 ..< m, 0...]
                let bitDiff = abs(got.asType(.float32) - refSlice.asType(.float32)).max().item(Float.self)
                #expect(bitDiff == 0.0, "M=1 vs M=\(m) diverged by \(bitDiff) for bits=\(cfg.bits) g=\(cfg.groupSize) \(cfg.dtype)")
            }
            let stock = MLX.quantizedMM(
                x16, wq, scales: sc, biases: biases,
                transpose: true, groupSize: cfg.groupSize, bits: cfg.bits, mode: .affine
            )
            let stockDiff = abs(expected16.asType(.float32) - stock.asType(.float32)).max().item(Float.self)
            let tol: Float = cfg.dtype == .float32 ? 1e-4 : (cfg.dtype == .float16 ? 5e-3 : 2e-2)
            #expect(stockDiff < tol, "Parity kernel vs stock quantizedMM diff \(stockDiff) >= \(tol) for bits=\(cfg.bits)")
        }
        try verifyDenseHeadBitExactAcrossBatchRows()
    }

    private func verifyDenseHeadBitExactAcrossBatchRows() throws {
        let wVals: [Float] = (0 ..< (37 * 64)).map { Float(($0 % 23) - 11) * 0.03 }
        let xVals: [Float] = (0 ..< (16 * 64)).map { Float((($0 * 5) % 19) - 9) * 0.04 }
        for dtype in [DType.float16, .bfloat16, .float32] {
            let w = MLXArray(wVals, [37, 64]).asType(dtype)
            let x16 = MLXArray(xVals, [1, 16, 64]).asType(dtype)
            let singleRows = try (0 ..< 16).map { row in
                try #require(MuseGlimmerParityAffineKernel.denseMatmulIfEligible(x16[0..., row ..< (row + 1), 0...], weight: w))
            }
            let expected = concatenated(singleRows, axis: 1)
            let batch16 = try #require(MuseGlimmerParityAffineKernel.denseMatmulIfEligible(x16, weight: w))
            #expect(abs(batch16.asType(.float32) - expected.asType(.float32)).max().item(Float.self) == 0.0)
            let stock = MLX.matmul(x16, w.transposed())
            let tol: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 5e-3 : 2e-2)
            #expect(abs(batch16.asType(.float32) - stock.asType(.float32)).max().item(Float.self) < tol)
        }
    }

    @Test("MACaQ 3-bit MuseGlimmerTextModel M=1 sequential matches M=2, 4, 8, 16 multi-step forward logits and argmax")
    func singleStepVsMultiStepLogitAndArgMaxParity() throws {
        let variants: [(is30BScale: Bool, options: MACaQ3GlimmerOptions)] = [
            (false, MACaQ3GlimmerOptions(dtype: .float16, quantizeHeadBits: 6, useQ3Kernel: false, withRowScale: false)),
            (false, MACaQ3GlimmerOptions(dtype: .bfloat16, quantizeHeadBits: 6, useQ3Kernel: true, withRowScale: true)),
            (false, MACaQ3GlimmerOptions(dtype: .bfloat16, quantizeHeadBits: nil, useQ3Kernel: false, withRowScale: false)),
            (true, MACaQ3GlimmerOptions(dtype: .bfloat16, quantizeHeadBits: 6, useQ3Kernel: false, withRowScale: true)),
            (true, MACaQ3GlimmerOptions(dtype: .float16, quantizeHeadBits: 6, useQ3Kernel: true, withRowScale: false)),
        ]
        let prefix: [Int32] = [3, 17, 42, 88, 19, 7, 101, 55, 12, 64, 91, 23]
        let suffix: [Int32] = [4, 29, 73, 11, 58, 99, 6, 33, 81, 14, 47, 120, 9, 62, 18, 77]

        for variant in variants {
            let model = variant.is30BScale
                ? try W40GlimmerMACaQFixture.make30BScaleMACaQ3(variant.options)
                : try W40GlimmerMACaQFixture.makeTinyGlimmerMACaQ3(variant.options)
            try #require(!model.training)
            let probeX = MLXArray.zeros([1, 1, model.configuration.hiddenSize], dtype: variant.options.dtype)
            try #require(MuseGlimmerMACaQSupport.sharedWHTInput(probeX, like: model.model.layers[0].selfAttention.queryProj) != nil)
            for m in [2, 4, 8, 16] {
                let stepTokens = Array(suffix.prefix(m))
                let seqCache = try model.newCache(parameters: nil)
                eval(model(MLXArray(prefix).reshaped(1, prefix.count), cache: seqCache))
                var seqRows: [MLXArray] = []
                for tok in stepTokens {
                    let row = model(MLXArray([tok]).reshaped(1, 1), cache: seqCache)
                    eval(row)
                    seqRows.append(row)
                }
                let seqLogits = concatenated(seqRows, axis: 1).asType(.float32)

                let multiCache = try model.newCache(parameters: nil)
                eval(model(MLXArray(prefix).reshaped(1, prefix.count), cache: multiCache))
                let multiLogits = model(MLXArray(stepTokens).reshaped(1, m), cache: multiCache).asType(.float32)
                eval(seqLogits, multiLogits)

                let maxDiff = abs(seqLogits - multiLogits).max().item(Float.self)
                #expect(maxDiff <= 1e-3, "M=1 vs M=\(m) logit drift \(maxDiff) > 1e-3 (30BScale=\(variant.is30BScale), dtype=\(variant.options.dtype))")
                let seqArgMax = MLX.argMax(seqLogits, axis: -1).asArray(Int32.self)
                let multiArgMax = MLX.argMax(multiLogits, axis: -1).asArray(Int32.self)
                #expect(seqArgMax == multiArgMax, "ArgMax mismatch at M=\(m): \(seqArgMax) vs \(multiArgMax)")
            }
        }
    }
}

extension W40GlimmerDFlashMACaQParityTests {
    @Test("MACaQ 3-bit MuseGlimmer + DFlash-2 achieves 100% exact 36-token greedy parity in FP16 and BF16 across accepted and rejected rounds")
    func endToEndMACaQ3DFlash2GreedyParityFP16AndBF16() throws {
        let prompt: [Int32] = [3, 17, 42, 88, 19, 7, 51, 93]
        let generateCount = 36
        let cases: [(is30BScale: Bool, options: MACaQ3GlimmerOptions)] = [
            (false, MACaQ3GlimmerOptions(dtype: .float16, quantizeHeadBits: 6, useQ3Kernel: false, withRowScale: false)),
            (false, MACaQ3GlimmerOptions(dtype: .bfloat16, quantizeHeadBits: 6, useQ3Kernel: false, withRowScale: true)),
            (false, MACaQ3GlimmerOptions(dtype: .bfloat16, quantizeHeadBits: nil, useQ3Kernel: true, withRowScale: false)),
            (true, MACaQ3GlimmerOptions(dtype: .bfloat16, quantizeHeadBits: 6, useQ3Kernel: false, withRowScale: false)),
        ]

        for testCase in cases {
            let plainModel = testCase.is30BScale
                ? try W40GlimmerMACaQFixture.make30BScaleMACaQ3(testCase.options)
                : try W40GlimmerMACaQFixture.makeTinyGlimmerMACaQ3(testCase.options)
            let baseline = try W40GlimmerMACaQFixture.plainGreedyTokens(plainModel, prompt: prompt, maxTokens: generateCount)
            try #require(baseline.count == generateCount)

            let specModel = testCase.is30BScale
                ? try W40GlimmerMACaQFixture.make30BScaleMACaQ3(testCase.options)
                : try W40GlimmerMACaQFixture.makeTinyGlimmerMACaQ3(testCase.options)
            let hidden = specModel.configuration.hiddenSize
            let draft = try W40GlimmerMACaQFixture.makeDeterministicDraft(
                hiddenSize: hidden, dtype: testCase.options.dtype, blockSize: 16, tapStyle: .blockInput
            )
            specModel.dflashTargetLayerIds = [0, 2]
            specModel.dflashTapStyle = .blockInput
            let sidecar = DFlashSidecarAdapter(draftModel: draft, targetHiddenSize: hidden)
            let greedyParams = GenerateParameters(maxTokens: generateCount, temperature: 0)
            var confIter = try ConfidenceMTPSpeculativeIterator(
                input: LMInput(tokens: MLXArray(prompt)),
                mainModel: specModel,
                drafter: sidecar,
                parameters: greedyParams,
                options: ConfidenceMTPOptions(blockSize: 16)
            )
            var specOut: [Int] = []
            while let tok = confIter.next() { specOut.append(tok) }
            #expect(specOut == baseline, "ConfidenceMTPSpeculativeIterator diverged (30BScale=\(testCase.is30BScale), \(testCase.options.dtype))")
            #expect(confIter.passthroughReason == nil && confIter.proposedCount > 0)

            try verifyScriptedAcceptedAndRejectedRounds(
                is30BScale: testCase.is30BScale, options: testCase.options, prompt: prompt, baseline: baseline
            )
        }
    }

    @Test("MACaQ 3-bit MuseGlimmer DFlash2SpeculativeRunner matches soloGreedy across 36 tokens and exercises SWA rewind")
    func dflash2SpeculativeRunnerMatchesSoloGreedyOnMACaQ3() throws {
        let promptInts = [3, 17, 42, 88, 19, 7, 51, 93]
        for dtype in [DType.float16, .bfloat16] {
            let options = MACaQ3GlimmerOptions(dtype: dtype, quantizeHeadBits: 6, useQ3Kernel: true, withRowScale: true)
            let model = try W40GlimmerMACaQFixture.makeTinyGlimmerMACaQ3(options)
            model.dflashTargetLayerIds = [0, 2]
            model.dflashTapStyle = .blockInput
            let draft = try W40GlimmerMACaQFixture.makeDeterministicDraft(
                hiddenSize: model.configuration.hiddenSize, dtype: dtype, blockSize: 15, tapStyle: .blockInput
            )
            let target = W40GlimmerRunnerTargetAdapter(model)
            let targetIO = Qwen4SharedTargetIO(
                embed: { model.model.embedTokens($0) },
                project: { model.projectLogits($0) }
            )
            let req = DFlash2SpeculativeRunner.Request(promptTokens: promptInts, maxNewTokens: 36)
            let solo = try DFlash2SpeculativeRunner.soloGreedy(target: target, request: req)
            let soloGen = Array(solo.dropFirst(promptInts.count))
            let spec = try DFlash2SpeculativeRunner.generateGreedy(
                target: target, drafter: draft, targetIO: targetIO, request: req
            )
            #expect(spec.generatedTokens.count == 36)
            #expect(spec.generatedTokens == soloGen, "DFlash2SpeculativeRunner diverged from soloGreedy in \(dtype)")
            #expect(spec.telemetry.roundCount > 0 && spec.telemetry.draftTokenCount > 0)
        }
    }
}

extension W40GlimmerDFlashMACaQParityTests {
    @Test("MACaQ 3-bit MuseGlimmer .blockInput vs .output tap capture and >32-token prefill last-row logits parity")
    func tapCaptureContractAndLongPrefillParity() throws {
        let options = MACaQ3GlimmerOptions(dtype: .bfloat16, quantizeHeadBits: 6, useQ3Kernel: false, withRowScale: false)
        let model = try W40GlimmerMACaQFixture.makeTinyGlimmerMACaQ3(options)
        let prompt5 = MLXArray([Int32(3), 17, 42, 88, 19]).reshaped(1, 5)
        let refsCompiled = try W40GlimmerMACaQFixture.manualCompiledLayerOutputs(model, tokens: prompt5)
        let refsProbed = W40GlimmerMACaQFixture.manualLayerOutputs(model, tokens: prompt5)
        try #require(refsCompiled.count == 4 && refsProbed.count == 4)
        let expectedCompiledFused = concatenated([refsCompiled[0], refsCompiled[2]], axis: -1).asType(.float32)
        let expectedProbedFused = concatenated([refsProbed[0], refsProbed[2]], axis: -1).asType(.float32)

        for style in [DFlashTapStyle.output, .blockInput] {
            model.dflashTargetLayerIds = [0, 2]
            model.dflashTapStyle = style
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            let out = model(LMInput.Text(tokens: prompt5), cache: try model.newCache(parameters: nil), state: state)
            let got = try #require(out.state?[mtpLastHiddenStatesKey]).asType(.float32)
            eval(expectedCompiledFused, got)
            #expect(got.shape == [1, 5, 128])
            #expect(abs(got).max().item(Float.self) > 1e-3)
            #expect(abs(got - expectedCompiledFused).max().item(Float.self) <= 1e-3)
        }

        var auxCfg = DFlash2Config(hiddenSize: 64, numHiddenLayers: 1, numAttentionHeads: 4, blockSize: 4, maskTokenId: 1, targetLayerIds: [0, 2])
        auxCfg.targetHiddenSize = 64
        auxCfg.tapStyle = .blockInput
        model.dflashTargetLayerIds = nil
        let wrapped = DFlashAuxTargetModel(inner: model, config: auxCfg)
        var probeState = LMOutput.State()
        probeState[mtpEmitFlagKey] = true
        let probeOut = wrapped(LMInput.Text(tokens: prompt5), cache: try wrapped.newCache(parameters: nil), state: probeState)
        let probed = try #require(probeOut.state?[mtpLastHiddenStatesKey]).asType(.float32)
        eval(probed, expectedProbedFused)
        #expect(abs(probed - expectedProbedFused).max().item(Float.self) <= 1e-3)

        let longPrompt: [Int32] = (0 ..< 40).map { Int32(($0 * 13 + 7) % 256) }
        let plainModel = try W40GlimmerMACaQFixture.makeTinyGlimmerMACaQ3(options)
        let plainLong = try W40GlimmerMACaQFixture.plainGreedyTokens(plainModel, prompt: longPrompt, maxTokens: 32, lastRowPrefill: true)
        let specModel = try W40GlimmerMACaQFixture.makeTinyGlimmerMACaQ3(options)
        specModel.dflashTargetLayerIds = [0, 2]
        specModel.dflashTapStyle = .blockInput
        let draft = try W40GlimmerMACaQFixture.makeDeterministicDraft(hiddenSize: 64, dtype: .bfloat16, blockSize: 16, tapStyle: .blockInput)
        let sidecar = DFlashSidecarAdapter(draftModel: draft, targetHiddenSize: 64)
        var confIter = try ConfidenceMTPSpeculativeIterator(
            input: LMInput(tokens: MLXArray(longPrompt)),
            mainModel: specModel,
            drafter: sidecar,
            parameters: GenerateParameters(maxTokens: 32, temperature: 0),
            options: ConfidenceMTPOptions(blockSize: 16)
        )
        var specLong: [Int] = []
        while let tok = confIter.next() { specLong.append(tok) }
        #expect(specLong == plainLong)
        #expect(confIter.passthroughReason == nil && confIter.proposedCount > 0)
    }

    private func verifyScriptedAcceptedAndRejectedRounds(
        is30BScale: Bool,
        options: MACaQ3GlimmerOptions,
        prompt: [Int32],
        baseline: [Int]
    ) throws {
        let params = GenerateParameters(maxTokens: baseline.count, temperature: 0)
        for mode in [W40ScriptedGlimmerDrafter.Mode.exact, .partialFirst, .allWrong] {
            let target = is30BScale
                ? try W40GlimmerMACaQFixture.make30BScaleMACaQ3(options)
                : try W40GlimmerMACaQFixture.makeTinyGlimmerMACaQ3(options)
            target.dflashTargetLayerIds = [0, 2]
            let drafter = W40ScriptedGlimmerDrafter(continuation: baseline, promptLength: prompt.count, mode: mode, maxBlockSize: 8)
            var iter = try ConfidenceMTPSpeculativeIterator(
                input: LMInput(tokens: MLXArray(prompt)),
                mainModel: target,
                drafter: drafter,
                parameters: params,
                options: ConfidenceMTPOptions(blockSize: 8)
            )
            var out: [Int] = []
            while let tok = iter.next() { out.append(tok) }
            #expect(out == baseline, "Scripted \(mode) diverged (30BScale=\(is30BScale), \(options.dtype))")
            #expect(iter.passthroughReason == nil && iter.proposedCount > 0)
            switch mode {
            case .exact: #expect(iter.acceptedCount == iter.proposedCount)
            case .partialFirst: #expect(iter.acceptedCount > 0 && iter.acceptedCount < iter.proposedCount)
            case .allWrong: #expect(iter.acceptedCount == 0)
            }
        }
    }
}

extension W40GlimmerDFlashMACaQParityTests {
    @Test("MuseGlimmerParityAttention 16:1 GQA D=128 verify matches sequential M=1 decode16to1 bit-for-bit on SWA wrap and KVCacheSimple")
    func gqa16to1HeadDim128VerifyBitExactParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let json = """
            {"model_type":"muse_glimmer_text","hidden_size":128,"num_hidden_layers":2,"intermediate_size":128,
             "num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"vocab_size":256,
             "sliding_window":16,"qk_scale_factor":3.87,"output_multiplier":0.19611613,
             "final_logit_softcapping":20.0,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,
             "layer_types":["sliding_attention","full_attention"],
             "layer_rope_theta":[500000.0,0.0],"tie_word_embeddings":false}
            """
        let cfg = try MuseGlimmerTextConfiguration.decodeFlexible(from: Data(json.utf8))
        let swaAttn = MuseGlimmerTextAttention(cfg, layerIndex: 0)
        let fullAttn = MuseGlimmerTextAttention(cfg, layerIndex: 1)
        swaAttn.train(false)
        fullAttn.train(false)
        let posDummy = MLXArray([Int32(0)]).reshaped(1, 1)

        for dtype in [DType.float16, .bfloat16] {
            let total = 40
            let qAll = MLXArray((0 ..< (32 * total * 128)).map { Float((($0 * 7) % 29) - 14) * 0.03 }, [1, 32, total, 128]).asType(dtype)
            let kAll = MLXArray((0 ..< (2 * total * 128)).map { Float((($0 * 11) % 31) - 15) * 0.03 }, [1, 2, total, 128]).asType(dtype)
            let vAll = MLXArray((0 ..< (2 * total * 128)).map { Float((($0 * 13) % 23) - 11) * 0.03 }, [1, 2, total, 128]).asType(dtype)
            for (attn, isSWA) in [(swaAttn, true), (fullAttn, false)] {
                let seqCache: KVCache = isSWA ? MuseGlimmerSWACache(window: 16, maxVerifyTokens: 16) : KVCacheSimple()
                let batchCache: KVCache = isSWA ? MuseGlimmerSWACache(window: 16, maxVerifyTokens: 16) : KVCacheSimple()
                var seqOuts: [MLXArray] = []
                for step in 0 ..< total {
                    let ctx = MuseGlimmerLayerStepContext(mask: .none, cache: seqCache, positions: posDummy, probe: nil, useCompiled: true, standardCausalMask: true)
                    seqOuts.append(MuseGlimmerParityAttention.attendCompiledStep(
                        attention: attn,
                        queries: qAll[0..., 0..., step ..< (step + 1), 0...],
                        keys: kAll[0..., 0..., step ..< (step + 1), 0...],
                        values: vAll[0..., 0..., step ..< (step + 1), 0...],
                        context: ctx
                    ))
                }
                let expected = concatenated(seqOuts, axis: 2).asType(.float32)
                var batchOuts: [MLXArray] = []
                var cursor = 0
                for chunk in [8, 4, 16, 12] {
                    let ctx = MuseGlimmerLayerStepContext(mask: .causal, cache: batchCache, positions: posDummy, probe: nil, useCompiled: true, standardCausalMask: true)
                    batchOuts.append(MuseGlimmerParityAttention.attendCompiledStep(
                        attention: attn,
                        queries: qAll[0..., 0..., cursor ..< (cursor + chunk), 0...],
                        keys: kAll[0..., 0..., cursor ..< (cursor + chunk), 0...],
                        values: vAll[0..., 0..., cursor ..< (cursor + chunk), 0...],
                        context: ctx
                    ))
                    cursor += chunk
                }
                let got = concatenated(batchOuts, axis: 2).asType(.float32)
                eval(expected, got)
                let diff = abs(expected - got).max().item(Float.self)
                #expect(diff == 0.0, "16:1 GQA D=128 verify diverged by \(diff) (swa=\(isSWA), dtype=\(dtype))")
            }
        }
    }
}
