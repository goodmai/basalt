import Foundation
import ArgumentParser
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private struct StubVocabTokenizer: MLXLMCommon.Tokenizer {
    let pieces: [Int: String]
    let rawTokens: [Int: String]
    let specialIDs: Set<Int>
    let bosToken: String?
    let eosToken: String?
    let unknownToken: String?

    init(
        pieces: [Int: String],
        rawTokens: [Int: String] = [:],
        specialIDs: Set<Int> = [],
        bosToken: String? = "<bos>",
        eosToken: String? = "<eos>",
        unknownToken: String? = "<unk>"
    ) {
        self.pieces = pieces
        self.rawTokens = rawTokens
        self.specialIDs = specialIDs
        self.bosToken = bosToken
        self.eosToken = eosToken
        self.unknownToken = unknownToken
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.compactMap { id in
            if skipSpecialTokens, specialIDs.contains(id) { return nil }
            return pieces[id]
        }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? {
        if let match = rawTokens.first(where: { $0.value == token })?.key { return match }
        return pieces.first(where: { $0.value == token })?.key
    }

    func convertIdToToken(_ id: Int) -> String? {
        rawTokens[id] ?? pieces[id]
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        []
    }
}

private final class TiedTinyLM: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    init(embedding: Embedding) {
        _embedTokens.wrappedValue = embedding
    }
}

@Suite("LookAtMyQuant P5: Bit-exact lm_head vocabulary slicing (--vocab-codec full | latin | latin-cyrillic)", .serialized)
struct VocabCodecSlicingTests {
    @Test("VocabCodec parses defaults strictly to full and rejects unknown codecs")
    func codecParsingAndDefaults() throws {
        #expect(try VocabCodec.parse(nil) == .full)
        #expect(try VocabCodec.parse("full") == .full)
        #expect(try VocabCodec.parse(" latin ") == .latin)
        #expect(try VocabCodec.parse("LATIN-CYRILLIC") == .latinCyrillic)
        #expect(try VocabCodec.parse("latin_cyrillic") == .latinCyrillic)
        #expect(VocabCodec.defaultCodec == .full)
        #expect(throws: BasaltError.self) {
            _ = try VocabCodec.parse("klingon")
        }
    }

    @Test("full codec preserves 100% of rows by default including non-Latin scripts")
    func fullCodecPreservesAllRows() throws {
        let tokens = ["<bos>", "hello", "мир", "世界", "مرحبا", "नमस्ते", "🚀", "αβγ"]
        let plan = VocabCodecCore.buildPlan(codec: .full, vocabSize: tokens.count) { tokens[$0] }
        #expect(plan.isIdentity)
        #expect(plan.compactVocabSize == tokens.count)
        #expect(plan.droppedCount == 0)
        #expect(plan.keptTokenIDs == Array(0 ..< tokens.count))
        #expect(plan.keptMask == Array(repeating: true, count: tokens.count))
        #expect(try plan.remapCompactIDs([0, 3, 7]) == [0, 3, 7])
    }

    @Test("latin codec keeps special/control/tool tokens, ASCII/Latin-Ext, punctuation/math/symbols, and slices non-Latin scripts")
    func latinCodecMaskAndBoundaries() throws {
        let tokens: [(piece: String, expectKept: Bool)] = [
            ("<|im_start|>", true),
            ("<tool_call>", true),
            ("<think>", true),
            ("special-nonlatin-\u{4E2D}", true),
            ("hello", true),
            ("café naïve über łódź", true),
            ("a\u{036F}", true),
            ("b\u{0370}", false),
            ("c\u{1FFF}", false),
            ("▁token", true),
            ("—…€→∑√≤≠✓\u{2000}\u{2BFF}", true),
            ("d\u{2C00}", false),
            ("мир", false),
            ("世界", false),
            ("مرحبا", false),
            ("नमस्ते", false),
            ("한국어", false),
            ("สวัสดี", false),
            ("שלום", false),
            ("🚀", false),
            ("\u{FFFD}", false),
            ("helloмир", false),
            ("", true),
        ]
        let plan = VocabCodecCore.buildPlan(
            codec: .latin,
            vocabSize: tokens.count,
            specialTokenIDs: [3]
        ) { tokens[$0].piece }

        #expect(plan.keptMask == tokens.map(\.expectKept))
        for (compact, canonical) in plan.keptTokenIDs.enumerated() {
            #expect(plan.compactID(forCanonical: canonical) == compact)
            #expect(plan.canonicalID(forCompact: compact) == canonical)
        }
        #expect(plan.compactID(forCanonical: 12) == nil)
        #expect(try plan.remapCompactIDs([0, 1, 3]) == [0, 1, 3])
        #expect(plan.remapCanonicalIDs([0, 12, 1, 13]) == [0, 1])
        #expect(throws: BasaltError.self) {
            _ = try plan.remapCompactIDs([plan.compactVocabSize])
        }
    }

    @Test("latin-cyrillic codec retains Cyrillic ranges alongside Latin/ASCII/math while slicing CJK, Arabic, Devanagari, Hangul, Greek, and emoji")
    func latinCyrillicAndExtensibleProfiles() {
        let tokens: [(piece: String, expectLatin: Bool, expectLatinCyrillic: Bool)] = [
            ("<bos>", true, true),
            ("swift_code_42", true, true),
            ("café ∑ →", true, true),
            ("Привет мир", false, true),
            ("Ёжик ѣ і", false, true),
            ("\u{1C80}\u{2DE0}\u{A640}", false, true),
            ("你好世界", false, false),
            ("مرحبا", false, false),
            ("नमस्ते", false, false),
            ("한국어", false, false),
            ("αβγ", false, false),
            ("🔥", false, false),
        ]
        let latinPlan = VocabCodecCore.buildPlan(codec: .latin, vocabSize: tokens.count, specialTokenIDs: [0]) { tokens[$0].piece }
        let ruEnPlan = VocabCodecCore.buildPlan(codec: .latinCyrillic, vocabSize: tokens.count, specialTokenIDs: [0]) { tokens[$0].piece }
        #expect(latinPlan.keptMask == tokens.map(\.expectLatin))
        #expect(ruEnPlan.keptMask == tokens.map(\.expectLatinCyrillic))

        let cjkProfile = VocabScriptProfile.latin.union(VocabScriptProfile(ranges: VocabScriptProfile.cjkRanges))
        let cjkPlan = VocabCodecCore.buildPlan(profile: cjkProfile, vocabSize: tokens.count, specialTokenIDs: [0]) { tokens[$0].piece }
        #expect(cjkPlan.keptMask[6] == true)
        #expect(cjkPlan.keptMask[3] == false)
        #expect(cjkPlan.keptMask[7] == false)
    }

    @Test("VocabSlicedLMHead.buildPlan preserves special/control/tool tokens from tokenizer metadata and decodes byte-level BPE tokens before filtering")
    func buildPlanWithTokenizerAndDirectoryMetadata() throws {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("vocab-codec-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let tokConfig = #"{"added_tokens_decoder":{"4":{"content":"<tool_call>","special":true},"5":{"content":"<custom_\u4E2D>","special":true}}}"#
        try Data(tokConfig.utf8).write(to: tempDir.appendingPathComponent("tokenizer_config.json"))

        let tokenizer = StubVocabTokenizer(
            pieces: [
                0: "<bos>",
                1: "<eos>",
                2: "<unk>",
                3: "hello",
                4: "<tool_call>",
                5: "<custom_\u{4E2D}>",
                6: "世界",
                7: "привет",
                8: "▁math∑",
            ],
            rawTokens: [
                0: "<bos>",
                1: "<eos>",
                2: "<unk>",
                3: "hello",
                4: "<tool_call>",
                5: "<custom_\u{4E2D}>",
                6: "ä¸ĸçķĮ",
                7: "Ð¿ÑĢÐ¸Ð²ÐµÑĤ",
                8: "▁math∑",
            ],
            specialIDs: [0, 1, 2]
        )

        let latinPlan = VocabSlicedLMHead.buildPlan(codec: .latin, vocabSize: 9, tokenizer: tokenizer, modelDirectory: tempDir)
        #expect(latinPlan.keptMask == [true, true, true, true, true, true, false, false, true])

        let cyrPlan = VocabSlicedLMHead.buildPlan(codec: .latinCyrillic, vocabSize: 9, tokenizer: tokenizer, modelDirectory: tempDir)
        #expect(cyrPlan.keptMask == [true, true, true, true, true, true, false, true, true])
    }
}

extension VocabCodecSlicingTests {
    @Test("Dense Linear slicing matches full lm_head bit-exactly on every kept row with and without bias", arguments: [false, true])
    func denseLinearBitExactParity(withBias: Bool) throws {
        let vocabSize = 48
        let hiddenDim = 32
        let key = MLXRandom.key(withBias ? 101 : 102)
        let weight = MLXRandom.normal([vocabSize, hiddenDim], key: key).asType(.float32)
        let bias: MLXArray? = withBias ? MLXRandom.normal([vocabSize], key: MLXRandom.key(103)).asType(.float32) : nil
        let head = Linear(weight: weight, bias: bias)
        let plan = makeAlternatingPlan(vocabSize: vocabSize, keepPattern: [true, false, true])
        let sliced = try VocabSlicedLMHead.slice(head: head, plan: plan)

        let hidden = MLXRandom.normal([2, 3, hiddenDim], key: MLXRandom.key(104)).asType(.float32)
        let fullLogits = head(hidden)
        let expectedKept = fullLogits.take(sliced.keptIndices, axis: -1)
        let actualKept = sliced.project(hidden)
        eval(expectedKept, actualKept)

        assertBitExactFloatEqual(actualKept, expectedKept)
        try assertArgmaxAndTopKParity(sliced: sliced, fullLogits: fullLogits, hidden: hidden, k: 5)
    }

    @Test("QuantizedLinear slicing matches full quantized head bit-exactly across affine-4, affine-8, and mxfp4", arguments: [0, 1, 2])
    func quantizedLinearBitExactParity(variant: Int) throws {
        let vocabSize = 48
        let hiddenDim = 64
        let denseWeight = MLXRandom.normal([vocabSize, hiddenDim], key: MLXRandom.key(UInt64(200 + variant))).asType(.float32)
        let bias: MLXArray? = variant == 1 ? MLXRandom.normal([vocabSize], key: MLXRandom.key(250)).asType(.float32) : nil
        let (groupSize, bits, mode): (Int, Int, QuantizationMode) = switch variant {
        case 0: (64, 4, .affine)
        case 1: (32, 8, .affine)
        default: (32, 4, .mxfp4)
        }
        let fullHead = QuantizedLinear(weight: denseWeight, bias: bias, groupSize: groupSize, bits: bits, mode: mode)
        let plan = makeAlternatingPlan(vocabSize: vocabSize, keepPattern: [true, true, false])
        let sliced = try VocabSlicedLMHead.slice(head: fullHead, plan: plan)

        for rows in [1, 5] {
            let hidden = MLXRandom.normal([rows, hiddenDim], key: MLXRandom.key(UInt64(300 + rows + variant))).asType(.float32)
            let fullLogits = fullHead(hidden)
            let expectedKept = fullLogits.take(sliced.keptIndices, axis: -1)
            let actualKept = sliced.project(hidden)
            eval(expectedKept, actualKept)
            assertBitExactFloatEqual(actualKept, expectedKept)
            try assertArgmaxAndTopKParity(sliced: sliced, fullLogits: fullLogits, hidden: hidden, k: 4)
        }
    }

    @Test("SmallMQuantizedLinear head slices cleanly to QuantizedLinear matching stock quantizedMM bit-exactly")
    func smallMQuantizedLinearSlicingParity() throws {
        let vocabSize = 64
        let hiddenDim = 64
        let denseWeight = MLXRandom.normal([vocabSize, hiddenDim], key: MLXRandom.key(290)).asType(.bfloat16)
        let stockHead = QuantizedLinear(weight: denseWeight, bias: nil, groupSize: 64, bits: 4, mode: .affine)
        let smallMHead = SmallMQuantizedLinear(replacing: stockHead)
        let plan = makeAlternatingPlan(vocabSize: vocabSize, keepPattern: [true, false, true])
        let sliced = try VocabSlicedLMHead.slice(head: smallMHead, plan: plan)

        let hidden = MLXRandom.normal([6, hiddenDim], key: MLXRandom.key(291)).asType(.bfloat16)
        let expectedKept = stockHead(hidden).take(sliced.keptIndices, axis: -1)
        let actualKept = sliced.project(hidden)
        eval(expectedKept, actualKept)
        assertBitExactFloatEqual(actualKept, expectedKept)
    }

    @Test("Raon1GlobalScaledLinear and tied Embedding/QuantizedEmbedding slicing preserve canonical lookup and bit-exact logits", arguments: [false, true])
    func tiedEmbeddingAndGlobalScaledParity(quantized: Bool) throws {
        let vocabSize = 36
        let hiddenDim = 32
        let plan = makeAlternatingPlan(vocabSize: vocabSize, keepPattern: [true, false, true, false])
        let denseWeight = MLXRandom.normal([vocabSize, hiddenDim], key: MLXRandom.key(400)).asType(.float32)
        let embedding: Embedding = quantized
            ? QuantizedEmbedding(weight: denseWeight, groupSize: 32, bits: 4, mode: .affine)
            : Embedding(weight: denseWeight)
        let model = TiedTinyLM(embedding: embedding)

        let hidden = MLXRandom.normal([1, 2, hiddenDim], key: MLXRandom.key(401)).asType(.float32)
        let fullLogits = model.embedTokens.asLinear(hidden)
        let droppedTokenInput = MLXArray([Int32(1), Int32(3)])
        let expectedEmbed = model.embedTokens(droppedTokenInput)

        let sliced = try VocabSlicedLMHead.install(in: model, plan: plan)
        let actualLogits = model.embedTokens.asLinear(hidden)
        let actualEmbed = model.embedTokens(droppedTokenInput)
        let expectedKept = fullLogits.take(sliced.keptIndices, axis: -1)
        eval(expectedKept, actualLogits, expectedEmbed, actualEmbed)

        assertBitExactFloatEqual(actualLogits, expectedKept)
        assertBitExactFloatEqual(actualEmbed, expectedEmbed)

        let raonWeight = MLXRandom.normal([vocabSize, hiddenDim], key: MLXRandom.key(402)).asType(.float32)
        let baseQ = QuantizedLinear(weight: raonWeight, bias: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: MLXArray(Float(0.5)))
        let raon = Raon1GlobalScaledLinear(
            weight: baseQ.weight,
            scales: baseQ.scales.asType(.uint8),
            globalScale: MLXArray(Array(repeating: Float(0.75), count: vocabSize)),
            bias: nil
        )
        let slicedRaon = try VocabSlicedLMHead.slice(head: raon, plan: plan)
        let raonFull = raon(hidden)
        let raonExpected = raonFull.take(slicedRaon.keptIndices, axis: -1)
        let raonActual = slicedRaon.project(hidden)
        eval(raonExpected, raonActual)
        assertBitExactFloatEqual(raonActual, raonExpected)
    }

    @Test("TinyModel.make(.qwen3) #228 parity: installed VocabSlicedLMHead produces bit-exact logits on every kept token")
    func tinyModelQwen3Parity() throws {
        let reference = try TinyModel.make(.qwen3)
        let slicedModel = try TinyModel.make(.qwen3)
        let plan = makeAlternatingPlan(vocabSize: 256, keepPattern: [true, true, false, false])

        let input = MLXArray([Int32(1), Int32(2), Int32(3), Int32(4)]).reshaped(1, 4)
        let referenceLogits = reference(input, cache: nil)
        let sliced = try VocabSlicedLMHead.install(in: slicedModel, plan: plan)
        let compactLogits = slicedModel(input, cache: nil)
        let expectedKept = referenceLogits.take(sliced.keptIndices, axis: -1)
        eval(expectedKept, compactLogits)

        #expect(compactLogits.dim(-1) == plan.compactVocabSize)
        assertBitExactFloatEqual(compactLogits, expectedKept)
    }

    @Test("VocabSlicedLMHead validates empty kept masks and mismatched vocab sizes")
    func slicingValidationRejectsInvalidPlans() {
        let head = Linear(weight: MLXArray.zeros([16, 8]), bias: nil)
        let emptyKept = VocabCodecCore.buildPlan(codec: .latin, vocabSize: 16) { _ in "世界" }
        #expect(throws: BasaltError.self) {
            _ = try VocabSlicedLMHead.slice(head: head, plan: emptyKept)
        }
        let oversized = VocabCodecCore.buildPlan(codec: .full, vocabSize: 32) { _ in "a" }
        #expect(throws: BasaltError.self) {
            _ = try VocabSlicedLMHead.slice(head: head, plan: oversized)
        }
    }
}

extension VocabCodecSlicingTests {
    @Test("ServeCommand, ComposeFile, ComposeSpec, and ServeConfigFile wire --vocab-codec with full as default")
    func cliAndComposeWiring() throws {
        #expect(ServeCommand.helpMessage().contains("--vocab-codec"))
        #expect(try ServeCommand.parse([]).vocabCodec.resolved == .full)
        #expect(try ServeCommand.parse(["--vocab-codec", "full"]).vocabCodec.resolved == .full)
        #expect(try ServeCommand.parse(["--vocab-codec", "latin"]).vocabCodec.resolved == .latin)
        #expect(try ServeCommand.parse(["--vocab-codec", "LATIN-CYRILLIC"]).vocabCodec.resolved == .latinCyrillic)
        #expect(throws: (any Error).self) {
            _ = try ServeCommand.parse(["--vocab-codec", "unknown"])
        }

        let baseYAML = "version: 1\nname: codec-test\nmodels:\n  chat:\n    source: org/model\npipeline:\n  answer: chat\n"
        let latinSpec = try ComposeFile.parse(baseYAML + "experimental:\n  vocab_codec: latin\n", file: "codec.yaml")
        #expect(latinSpec.experimental.vocabCodec == "latin")
        #expect(latinSpec.optionArguments.contains("--vocab-codec"))
        #expect(latinSpec.optionArguments.contains("latin"))
        #expect(try ServeCommand.parse(latinSpec.serveArguments).vocabCodec.resolved == .latin)

        let cyrSpec = try ComposeFile.parse(baseYAML + "experimental:\n  vocab_codec: latin-cyrillic\n", file: "codec.yaml")
        #expect(cyrSpec.experimental.vocabCodec == "latin-cyrillic")
        #expect(try ServeCommand.parse(cyrSpec.serveArguments).vocabCodec.resolved == .latinCyrillic)
        let fullSpec = try ComposeFile.parse(baseYAML + "experimental:\n  vocab_codec: full\n", file: "codec.yaml")
        let defaultSpec = try ComposeFile.parse(baseYAML, file: "codec.yaml")
        #expect(defaultSpec.experimentalRestartReason(to: fullSpec) == nil)
        #expect(latinSpec.experimentalRestartReason(to: cyrSpec)?.contains("vocab_codec") == true)
        #expect(latinSpec.experimentalRestartReason(to: latinSpec) == nil)

        var invalidSpec = latinSpec
        invalidSpec.experimental.vocabCodec = "bogus"
        #expect(invalidSpec.issues.contains { $0.path == "experimental.vocab_codec" })
        #expect(throws: (any Error).self) {
            _ = try ComposeFile.parse(baseYAML + "experimental:\n  vocab_codec: bogus\n", file: "codec.yaml")
        }

        let configTokens = try ServeConfigFile.tokens(
            yaml: "version: 1\ndefaults:\n  serve:\n    vocab_codec: latin-cyrillic\n",
            file: "basalt.yaml",
            cli: []
        )
        #expect(configTokens == ["--vocab-codec=latin-cyrillic"])
        #expect(try ServeCommand.parse(configTokens).vocabCodec.resolved == .latinCyrillic)
    }

    private func makeAlternatingPlan(vocabSize: Int, keepPattern: [Bool]) -> VocabCodecPlan {
        VocabCodecCore.buildPlan(codec: .latin, vocabSize: vocabSize, specialTokenIDs: [0]) { id in
            keepPattern[id % keepPattern.count] ? "tok_\(id)" : "слово_\(id)"
        }
    }

    private func assertBitExactFloatEqual(_ actual: MLXArray, _ expected: MLXArray) {
        #expect(actual.shape == expected.shape)
        let lhs = actual.asType(.float32).asArray(Float.self)
        let rhs = expected.asType(.float32).asArray(Float.self)
        #expect(lhs.count == rhs.count)
        for index in lhs.indices {
            #expect(lhs[index].bitPattern == rhs[index].bitPattern)
        }
    }

    private func assertArgmaxAndTopKParity(
        sliced: VocabSlicedLMHead,
        fullLogits: MLXArray,
        hidden: MLXArray,
        k: Int
    ) throws {
        let keptFull = fullLogits.take(sliced.keptIndices, axis: -1)
        let expectedArgmaxCompact = argMax(keptFull, axis: -1)
        let expectedArgmaxCanonical = sliced.keptIndices.take(expectedArgmaxCompact, axis: 0)
        let actualArgmaxCanonical = sliced.argmaxCanonical(hidden)
        eval(expectedArgmaxCanonical, actualArgmaxCanonical)
        #expect(actualArgmaxCanonical.asArray(Int32.self) == expectedArgmaxCanonical.asArray(Int32.self))

        let topK = sliced.topKCanonical(hidden, k: k)
        eval(topK.canonicalIDs, topK.logits)
        let canonicalIDs = topK.canonicalIDs.asArray(Int32.self).map(Int.init)
        let compactIDs = sliced.remapToCompact(canonicalIDs)
        #expect(compactIDs.count == canonicalIDs.count)
        let lastDim = fullLogits.dim(-1)
        let flatFull = fullLogits.asType(.float32).asArray(Float.self)
        let flatTopLogits = topK.logits.asType(.float32).asArray(Float.self)
        let rowCount = flatTopLogits.count / k
        for row in 0 ..< rowCount {
            for offset in 0 ..< k {
                let cid = canonicalIDs[row * k + offset]
                #expect(sliced.plan.keptMask[cid])
                let refVal = flatFull[row * lastDim + cid]
                #expect(flatTopLogits[row * k + offset].bitPattern == refVal.bitPattern)
            }
        }
    }
}
