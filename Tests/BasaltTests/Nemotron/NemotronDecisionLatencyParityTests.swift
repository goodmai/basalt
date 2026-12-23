@testable import BasaltCore
import Foundation
import MLX
import Testing
@testable import BasaltInference

@Suite("Nemotron Decision-8B bounded batched readout and sparse lm_head parity (#1692)")
struct NemotronDecisionLatencyParityTests {
    private static let ownQuestionTemplate = """
    {%- if decision_part != 'question' -%}
    {{- 'SYS\\n<|im_start|>user\\n' -}}
    {%- endif -%}
    {{- decision_content -}}
    {%- if decision_part != 'state' -%}
    {{- '<|im_end|>\\n<|im_start|>assistant\\n<think></think><SPECIAL_253>' -}}
    {%- endif -%}
    """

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
        config.modelMaxLength = 2_048
        config.maxPositionEmbeddings = 2_048
        let model = try TinyModel.makeNemotronDecision(config: config)
        let manifest = NemotronDecisionManifest(
            labels: [
                .noul: [.id(10), .id(11)],
                .choice: [.id(12), .id(13), .id(14)],
            ],
            temperatures: [.noul: 1.0, .choice: 1.0],
            layout: .stateSeesOwnQuestion
        )
        let prompt = try NemotronDecisionPrompt(template: Self.ownQuestionTemplate, maskTokenID: 253)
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

    @Test("canUseBatchedIsolated rejects skewed padding exceeding maxDenseTokens and accepts balanced batches")
    func batchedIsolatedGuardChecksPaddedBudget() {
        var skewedStateRanges: [Range<Int>] = []
        var skewedQuestionRanges: [Range<Int>] = []
        var cursor = 0
        for index in 0 ..< 32 {
            let qLen = index == 31 ? 4_000 : 100
            skewedStateRanges.append(cursor ..< cursor + 10)
            skewedQuestionRanges.append(cursor + 10 ..< cursor + qLen)
            cursor += qLen
        }
        let skewedPacked = NemotronPackedSequence(
            tokenIDs: Array(repeating: 1, count: cursor),
            positions: Array(0 ..< cursor),
            owners: Array(repeating: 0, count: cursor),
            stateRanges: skewedStateRanges,
            questionRanges: skewedQuestionRanges,
            marks: skewedQuestionRanges.map { $0.upperBound - 1 },
            layout: .stateSeesOwnQuestion
        )
        #expect(skewedPacked.tokenIDs.count == 7_100)
        #expect(!NemotronDecisionEngine.canUseBatchedIsolated(packed: skewedPacked))

        let balancedPacked = NemotronPackedSequence(
            tokenIDs: Array(repeating: 1, count: 400),
            positions: Array(0 ..< 400),
            owners: Array(repeating: 0, count: 400),
            stateRanges: [0 ..< 10, 100 ..< 110, 200 ..< 210, 300 ..< 310],
            questionRanges: [10 ..< 100, 110 ..< 200, 210 ..< 300, 310 ..< 400],
            marks: [99, 199, 299, 399],
            layout: .stateSeesOwnQuestion
        )
        #expect(NemotronDecisionEngine.canUseBatchedIsolated(packed: balancedPacked))
    }

    @Test("Skewed question lengths exceeding padded budget fall back to packed masked path with exact parity")
    func skewedLengthsFallBackWithParity() async throws {
        var config = TinyModel.nemotronDecisionConfig
        config.maskTokenId = 253
        config.stateEndTokenId = 254
        config.modelMaxLength = 8_192
        config.maxPositionEmbeddings = 8_192
        let model = try TinyModel.makeNemotronDecision(config: config)
        let manifest = NemotronDecisionManifest(
            labels: [.noul: [.id(10), .id(11)]],
            temperatures: [.noul: 1.0],
            layout: .stateSeesOwnQuestion
        )
        let prompt = try NemotronDecisionPrompt(template: Self.ownQuestionTemplate, maskTokenID: 253)
        let engine = NemotronDecisionEngine(
            model: model, tokenizer: ByteTokenizer(), prompt: prompt,
            manifest: manifest, modelID: "tiny-skewed", layout: .stateSeesOwnQuestion
        )
        var questions: [String: SystemOneQuestion] = [:]
        for i in 0 ..< 18 {
            questions[String(format: "s%02d", i)] = SystemOneQuestion(type: .noul, instructions: "ok?")
        }
        questions["zlong"] = SystemOneQuestion(type: .noul, instructions: String(repeating: "x", count: 600))
        let resp = try await engine.decide(SystemOneRequest(state: "st", questions: questions, calibrated: true))
        #expect(resp.usage.branchForwardCalls == 1)
        #expect(resp.answers.count == 19)
        let shortVal = try #require(resp.answers["s00"]?.noul)
        let longVal = try #require(resp.answers["zlong"]?.noul)
        #expect(shortVal.isFinite && longVal.isFinite)

        let shortSingle = try await engine.decide(SystemOneRequest(state: "st", questions: ["s00": questions["s00"]!], calibrated: true))
        let longSingle = try await engine.decide(SystemOneRequest(state: "st", questions: ["zlong": questions["zlong"]!], calibrated: true))
        #expect(abs(shortVal - (try #require(shortSingle.answers["s00"]?.noul))) < 1e-4)
        #expect(abs(longVal - (try #require(longSingle.answers["zlong"]?.noul))) < 1e-4)
    }
}
