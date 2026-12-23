import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Fused MoE ReLU2 kernel parity (#1692, #1686)", .serialized)
struct FusedMoEReLU2KernelTests {
    @Test("Fused dense affine ReLU2 FC1 matches reference across 2/3/4/6/8-bit, group sizes 32/64/128, and dtypes", arguments: [2, 3, 4, 6, 8])
    func denseFC1Parity(bits: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        for groupSize in [32, 64, 128] {
            for dtype in [DType.float32, .float16, .bfloat16] {
                let k = groupSize * 2
                let nOut = 17
                let x = MLXRandom.normal([3, k], key: MLXRandom.key(UInt64(bits * 100 + groupSize))).asType(dtype)
                let denseW = (MLXRandom.normal([nOut, k], key: MLXRandom.key(UInt64(bits * 1000 + groupSize))) * 0.25).asType(dtype)
                let (wq, scales, qbiases) = MLX.quantized(denseW, groupSize: groupSize, bits: bits, mode: .affine)
                let bias = (MLXRandom.normal([nOut], key: MLXRandom.key(42)) * 0.1).asType(dtype)
                let weights = MoEReLU2QuantWeights(
                    weight: wq, scales: scales, biases: try #require(qbiases),
                    bias: bias, groupSize: groupSize, bits: bits
                )
                let req = MoEReLU2FC1Request(x: x, weights: weights)
                let actual = FusedMoEReLU2Kernel.fc1ReLU2(req, useMetal: true).asType(.float32)
                let expected = FusedMoEReLU2Kernel.referenceFC1ReLU2(req).asType(.float32)
                let maxDiff = MLX.abs(actual - expected).max().item(Float.self)
                let tol: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 5e-3 : 2e-2)
                #expect(maxDiff <= tol)
            }
        }
    }

    @Test("Fused switch affine ReLU2 FC1 matches reference with out-of-range expert indices and DJ-12 small buffers")
    func switchFC1ParityAndDJ12() throws {
        guard Device.defaultDevice() == .gpu else { return }
        for bits in [2, 3, 4, 6, 8] {
            let numExperts = 2
            let nOut = 1
            let k = 32
            let groupSize = 32
            let x = MLXRandom.normal([1, 2, 1, k], key: MLXRandom.key(UInt64(10 + bits))).asType(.float32)
            let denseW = (MLXRandom.normal([numExperts, nOut, k], key: MLXRandom.key(UInt64(20 + bits))) * 0.5).asType(.float32)
            let (wq, scales, qbiases) = MLX.quantized(denseW, groupSize: groupSize, bits: bits, mode: .affine)
            let bias = MLXArray([Float(0.25), -0.5]).reshaped(numExperts, nOut)
            let indices = MLXArray([Int32(-1), 1]).reshaped(1, 2)
            let weights = MoEReLU2QuantWeights(
                weight: wq, scales: scales, biases: try #require(qbiases),
                bias: bias, groupSize: groupSize, bits: bits
            )
            let req = MoEReLU2FC1Request(x: x, weights: weights, indices: indices)
            #expect(FusedMoEReLU2Kernel.supportsFC1(req))
            #expect(scales.size < 8)
            #expect(bias.size < 8)
            let actual = FusedMoEReLU2Kernel.fc1ReLU2(req, useMetal: true).asType(.float32)
            let expected = FusedMoEReLU2Kernel.referenceFC1ReLU2(req).asType(.float32)
            let maxDiff = MLX.abs(actual - expected).max().item(Float.self)
            #expect(maxDiff <= 1e-4)
            #expect(actual[0, 0, 0, 0].item(Float.self) == 0.0)
        }
    }

    @Test("Fused ReLU2 down-reduce matches reference across 2/3/4/6/8-bit, Hadamard 0/32/64, and dtypes", arguments: [0, 32, 64])
    func downReduceParity(hadamardBlock: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let groupSize = 64
        let k = 128
        let nOut = 33
        let numExperts = 4
        let topK = 2
        for bits in [2, 3, 4, 6, 8] {
            for dtype in [DType.float32, .float16, .bfloat16] {
                let h1 = MLXRandom.normal([2, topK, k], key: MLXRandom.key(UInt64(hadamardBlock + bits))).asType(dtype)
                let denseW = (MLXRandom.normal([numExperts, nOut, k], key: MLXRandom.key(UInt64(200 + bits))) * 0.2).asType(dtype)
                let (wq, scales, qbiases) = MLX.quantized(denseW, groupSize: groupSize, bits: bits, mode: .affine)
                let bias = (MLXRandom.normal([numExperts, nOut], key: MLXRandom.key(77)) * 0.05).asType(dtype)
                let preScale: MLXArray? = hadamardBlock == 0 ? nil
                    : (MLXRandom.uniform(low: 0.5, high: 1.5, [numExperts, k], key: MLXRandom.key(99))).asType(dtype)
                let indices = MLXArray([Int32(0), 3, 2, -1]).reshaped(2, topK)
                let routerW = MLXArray([Float(0.6), 0.4, 0.7, 0.3]).reshaped(2, topK).asType(dtype)
                let weights = MoEReLU2QuantWeights(
                    weight: wq, scales: scales, biases: try #require(qbiases),
                    bias: bias, groupSize: groupSize, bits: bits
                )
                let req = MoEReLU2DownReduceRequest(
                    hidden: h1, indices: indices, routerWeights: routerW,
                    weights: weights, transform: MoEReLU2PreTransform(preScale: preScale, hadamardBlock: hadamardBlock)
                )
                #expect(FusedMoEReLU2Kernel.supportsDownReduce(req))
                let actual = FusedMoEReLU2Kernel.relu2DownReduce(req, useMetal: true).asType(.float32)
                let expected = FusedMoEReLU2Kernel.referenceReLU2DownReduce(req).asType(.float32)
                let maxDiff = MLX.abs(actual - expected).max().item(Float.self)
                let tol: Float = dtype == .float32 ? 1e-3 : (dtype == .float16 ? 2e-2 : 5e-2)
                #expect(maxDiff <= tol)
            }
        }
    }

    @Test("Fused ReLU2 down-reduce guards zero rows, NaN/Inf router weights, and supports CPU fallback")
    func downReduceNumericalAndFallback() throws {
        let k = 64
        let nOut = 5
        let numExperts = 2
        let h1 = MLXArray.zeros([1, 2, k], dtype: .float32)
        let denseW = MLXRandom.normal([numExperts, nOut, k], key: MLXRandom.key(303)).asType(.float32)
        let (wq, scales, qbiases) = MLX.quantized(denseW, groupSize: 64, bits: 4, mode: .affine)
        let indices = MLXArray([Int32(0), 1]).reshaped(1, 2)
        let routerW = MLXArray([Float.nan, Float.infinity]).reshaped(1, 2)
        let weights = MoEReLU2QuantWeights(
            weight: wq, scales: scales, biases: try #require(qbiases),
            groupSize: 64, bits: 4
        )
        let req = MoEReLU2DownReduceRequest(
            hidden: h1, indices: indices, routerWeights: routerW, weights: weights
        )
        let out = FusedMoEReLU2Kernel.relu2DownReduce(req, useMetal: true)
        let values = out.asArray(Float.self)
        #expect(values.allSatisfy { $0 == 0.0 && $0.isFinite })

        let cpuOut = Device.withDefaultDevice(.cpu) {
            FusedMoEReLU2Kernel.relu2DownReduce(req, useMetal: true)
        }
        #expect(cpuOut.asArray(Float.self).allSatisfy { $0 == 0.0 && $0.isFinite })
    }

    @Test("Quantized TinyModel NemotronLightning MoE exercises fused fc1/fc2 dispatch with exact indices, tokens, and bounded logits (#228)")
    func tinyModelLightningFusedDispatchParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try TinyModel.makeNemotronCascade3(seed: 16921, pattern: "ME*E", nRoutedExperts: 8, expertWidth: 64)
        let drafter = NemotronHMTPDraftModel(model.configuration, moeLatentSize: 64)
        let nonLatentMixer = NemotronLatentMoEMixer(model.configuration, moeLatentSize: nil)
        quantize(model: model, groupSize: 64, bits: 4, mode: .affine)
        quantize(model: drafter, groupSize: 64, bits: 4, mode: .affine)
        quantize(model: nonLatentMixer, groupSize: 64, bits: 4, mode: .affine)
        model.train(false)
        drafter.train(false)
        nonLatentMixer.train(false)
        eval(model, drafter, nonLatentMixer)
        let (embed, lmHead) = try #require(model.targetEmbeddingAndHead)
        let x = MLXRandom.normal([1, 1, 64], key: MLXRandom.key(7)).asType(.float32)

        func projectVocab(_ hidden: MLXArray) -> MLXArray {
            (lmHead.map { $0(hidden) } ?? embed.asLinear(hidden)).asType(.float32)
        }

        let latentMixers = drafter.modules().compactMap { $0 as? NemotronLatentMoEMixer }
        #expect(!latentMixers.isEmpty)
        for mixer in latentMixers + [nonLatentMixer] {
            let fusedRoute = mixer.gate(x)
            let stockRoute = mixer.gate(x)
            eval(fusedRoute.indices, stockRoute.indices)
            #expect(fusedRoute.indices.asArray(Int32.self) == stockRoute.indices.asArray(Int32.self))

            let latentIn = mixer.fc1LatentProj.map { $0(x) } ?? x
            let expanded = MLX.expandedDimensions(latentIn, axes: [-2, -3])
            if mixer.fc2LatentProj == nil {
                _ = try #require(mixer.switchMLP.fusedDownReduce(latentIn, indices: fusedRoute.indices, routerWeights: fusedRoute.weights))
            } else {
                _ = try #require(NemotronReLU2SwitchMLP.fusedFC1ReLU2(mixer.switchMLP.fc1, x: expanded, indices: fusedRoute.indices))
            }

            mixer.switchMLP.allowFusedKernels = true
            let fusedHidden = mixer(x)
            mixer.switchMLP.allowFusedKernels = false
            let stockHidden = mixer(x)
            mixer.switchMLP.allowFusedKernels = true

            let fusedVocab = projectVocab(fusedHidden)
            let stockVocab = projectVocab(stockHidden)
            eval(fusedVocab, stockVocab)
            #expect(MLX.isFinite(fusedVocab).all().item(Bool.self))
            #expect(MLX.isFinite(stockVocab).all().item(Bool.self))
            #expect(MLX.abs(fusedVocab - stockVocab).max().item(Float.self) <= 1e-3)
            #expect(fusedVocab[0, -1].argMax().item(Int32.self) == stockVocab[0, -1].argMax().item(Int32.self))
        }
    }
}

@Suite("Nemotron Decision-8B batched readout and sparse lm_head parity (#1692)")
struct NemotronDecisionReadoutSparseParityTests {
    @Test("Sparse label lm_head projection matches full readoutLogits for untied and tied TinyModel fixtures")
    func sparseLabelProjectionParity() throws {
        for tied in [false, true] {
            var config = TinyModel.nemotronDecisionConfig
            config.tieWordEmbeddings = tied
            let model = try TinyModel.makeNemotronDecision(config: config)
            let packed = try NemotronDecisionCore.pack(
                stateTokens: [10, 11, 12, 13],
                questionTokens: [[20, 21], [30, 31, 32]],
                config: config,
                layout: .stateSeesNoQuestions
            )
            let len = packed.tokenIDs.count
            let ids = MLXArray(packed.tokenIDs.map(Int32.init)).reshaped(1, len)
            let mask = MLXArray(try NemotronDecisionCore.attentionMask(for: packed)).reshaped(1, 1, len, len)
            let positions = MLXArray(packed.positions.map(Int32.init))
            let labelIDs: [Int32] = [2, 17, 64, 129, 250]
            let sparse = try model.readoutLabelLogits(
                ids, marks: packed.marks, labelTokenIDs: labelIDs, attentionMask: mask, positions: positions
            ).asType(.float32)
            let full = try model.readoutLogits(
                ids, marks: packed.marks, attentionMask: mask, positions: positions
            ).asType(.float32).take(MLXArray(labelIDs), axis: 1)
            let maxDiff = MLX.abs(sparse - full).max().item(Float.self)
            #expect(maxDiff <= 1e-4)
        }
    }

    @Test("Batched state_sees_own_question execution matches packed masked forward on equal and unequal question lengths")
    func batchedIsolatedMatchesPacked() throws {
        var config = TinyModel.nemotronDecisionConfig
        config.maskTokenId = 253
        config.stateEndTokenId = 254
        let model = try TinyModel.makeNemotronDecision(config: config)
        let labelIDs: [Int32] = [10, 11, 12, 13]
        for questions in [[[20, 21], [30, 31]], [[20, 21], [30, 31, 32, 33, 34]]] {
            let packed = try NemotronDecisionCore.pack(
                stateTokens: [5, 6, 7, 8],
                questionTokens: questions,
                config: config,
                layout: .stateSeesOwnQuestion
            )
            let len = packed.tokenIDs.count
            let fullIDs = MLXArray(packed.tokenIDs.map(Int32.init)).reshaped(1, len)
            let fullMask = MLXArray(try NemotronDecisionCore.attentionMask(for: packed)).reshaped(1, 1, len, len)
            let fullPos = MLXArray(packed.positions.map(Int32.init))
            let expected = try model.readoutLogits(
                fullIDs, marks: packed.marks, attentionMask: fullMask, positions: fullPos
            ).asType(.float32).take(MLXArray(labelIDs), axis: 1)

            let batch = questions.count
            let marks = (0 ..< batch).map { packed.questionRanges[$0].upperBound - packed.stateRanges[$0].lowerBound }
            let maxLen = try #require(marks.max())
            let needsPad = marks.contains { $0 < maxLen }
            var flatIDs: [Int32] = []
            var flatMask: [Bool] = []
            for i in 0 ..< batch {
                let start = packed.stateRanges[i].lowerBound
                let end = packed.questionRanges[i].upperBound
                flatIDs.append(contentsOf: packed.tokenIDs[start ..< end].map(Int32.init))
                let curLen = end - start
                if needsPad {
                    flatMask.append(contentsOf: repeatElement(true, count: curLen))
                    if curLen < maxLen {
                        flatIDs.append(contentsOf: repeatElement(Int32(0), count: maxLen - curLen))
                        flatMask.append(contentsOf: repeatElement(false, count: maxLen - curLen))
                    }
                }
            }
            let batchIDs = MLXArray(flatIDs).reshaped(batch, maxLen)
            let batchMask: MLXArray? = needsPad ? MLXArray(flatMask).reshaped(batch, 1, 1, maxLen) : nil
            let actual = try model.readoutBatchedLabelLogits(
                batchIDs, marks: marks, labelTokenIDs: labelIDs, attentionMask: batchMask
            ).asType(.float32)
            let maxDiff = MLX.abs(actual - expected).max().item(Float.self)
            #expect(maxDiff <= 1e-4)
        }
    }

    @Test("NemotronDecisionEngine produces consistent calibrated answers under state_sees_own_question with batched path")
    func engineBatchedOwnQuestionDecision() async throws {
        var config = TinyModel.nemotronDecisionConfig
        config.maskTokenId = 253
        config.stateEndTokenId = 254
        config.modelMaxLength = 1_024
        config.maxPositionEmbeddings = 1_024
        let model = try TinyModel.makeNemotronDecision(config: config)
        let manifest = NemotronDecisionManifest(
            labels: [
                .noul: [.id(10), .id(11)],
                .choice: [.id(12), .id(13), .id(14)],
            ],
            temperatures: [.noul: 1.0, .choice: 1.0],
            layout: .stateSeesOwnQuestion
        )
        let template = """
        {%- if decision_part != 'question' -%}
        {{- 'SYS\\n<|im_start|>user\\n' -}}
        {%- endif -%}
        {{- decision_content -}}
        {%- if decision_part != 'state' -%}
        {{- '<|im_end|>\\n<|im_start|>assistant\\n<think></think><SPECIAL_253>' -}}
        {%- endif -%}
        """
        let prompt = try NemotronDecisionPrompt(template: template, maskTokenID: 253)
        let engine = NemotronDecisionEngine(
            model: model, tokenizer: ByteTokenizer(), prompt: prompt,
            manifest: manifest, modelID: "tiny-own", layout: .stateSeesOwnQuestion
        )
        let req = SystemOneRequest(
            state: "status ok",
            questions: [
                "flag": SystemOneQuestion(type: .noul, instructions: "ok?"),
                "pick": SystemOneQuestion(type: .choice, instructions: "pick one", criteria: .named(["a": "first", "b": "second"])),
            ],
            calibrated: true
        )
        let resp = try await engine.decide(req)
        #expect(resp.usage.prefixEvaluations == 2)
        #expect(resp.usage.branchForwardCalls == 1)
        #expect(resp.usage.outputDecodingTokens == 0)
        #expect(resp.answers["flag"]?.noul != nil)
        #expect(resp.answers["pick"]?.choice != nil)
        let flagOnly = try await engine.decide(SystemOneRequest(state: "status ok", questions: ["flag": req.questions["flag"]!], calibrated: true))
        let diff = abs((resp.answers["flag"]?.noul ?? 0) - (flagOnly.answers["flag"]?.noul ?? 1))
        #expect(diff < 1e-4)
    }
}
