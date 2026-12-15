import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct ShortlistStubTokenizer: MLXLMCommon.Tokenizer {
    let pieces: [Int: String]
    let specialIDs: Set<Int>
    let bosToken: String? = "<bos>"
    let eosToken: String? = "<eos>"
    let unknownToken: String? = "<unk>"

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.compactMap { id in
            if skipSpecialTokens, specialIDs.contains(id) { return nil }
            return pieces[id]
        }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? {
        pieces.first(where: { $0.value == token })?.key
    }

    func convertIdToToken(_ id: Int) -> String? {
        pieces[id]
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        []
    }
}

private final class TiedShortlistHost: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    init(embedding: Embedding) {
        _embedTokens.wrappedValue = embedding
    }
}

@Suite("Issue #1400: DraftShortlistVocabulary with 1/8 OOV fallback and lossless full-vocab verification", .serialized)
struct DraftShortlistVocabularyTests {
    @Test("DraftShortlistBuilder exposes defaultPrefixRows=96_000, builds prefix/frequency masks, and refuses empty shortlists")
    func shortlistConstructionAndValidation() throws {
        #expect(DraftShortlistBuilder.defaultPrefixRows == 96_000)

        let prefixKeep = try DraftShortlistBuilder.buildPrefixKeepMask(
            vocabSize: 16,
            prefixRows: 4,
            addedTokenIDs: [-2, 12, 15, 99]
        )
        #expect(prefixKeep.count == 16)
        let prefixMask = try DraftShortlistMask(keep: prefixKeep)
        #expect(prefixMask.shortlistToGlobalIDs == [0, 1, 2, 3, 12, 15])
        #expect(prefixMask.shortlistID(forGlobal: 12) == 4)
        #expect(prefixMask.shortlistID(forGlobal: 10) == nil)
        #expect(try prefixMask.mapToGlobalIDs([0, 4, 5]) == [0, 12, 15])
        #expect(throws: BasaltError.self) {
            _ = try prefixMask.mapToGlobalIDs([6])
        }

        let tokenizer = ShortlistStubTokenizer(
            pieces: [0: "<bos>", 1: "<eos>", 11: "<tool_call>", 14: "世界"],
            specialIDs: [0, 1, 11]
        )
        let tokKeep = try DraftShortlistBuilder.buildPrefixKeepMask(
            vocabSize: 16,
            prefixRows: 4,
            tokenizer: tokenizer,
            extraAddedTokenIDs: [14]
        )
        let tokMask = try DraftShortlistMask(keep: tokKeep)
        #expect(tokMask.shortlistToGlobalIDs == [0, 1, 2, 3, 11, 14])

        let freqKeep = try DraftShortlistBuilder.buildTopFrequencyKeepMask(
            frequencies: [1.0, 5.0, 5.0, 0.5, 9.0, 2.0],
            topK: 2,
            requiredTokenIDs: [0]
        )
        #expect(try DraftShortlistMask(keep: freqKeep).shortlistToGlobalIDs == [0, 1, 4])

        assertInvalidShortlistRefusals()
    }

    @Test("coversPrompt enforces exact 1/8 (12.5%) missing-token threshold across multilingual and OOB prompts")
    func coversPromptThresholdAndMultilingualFallback() throws {
        var keep = [Bool](repeating: false, count: 256)
        for id in 0 ..< 96 {
            keep[id] = true
        }
        keep[200] = true
        let mask = try DraftShortlistMask(keep: keep)

        #expect(mask.coversPrompt([]))
        #expect(mask.coversPrompt([0, 1, 2, 3, 4, 5, 6, 150]))
        #expect(!mask.coversPrompt([0, 1, 2, 3, 4, 5, 150, 151]))
        #expect(!mask.coversPrompt([0, 1, 2, 3, 4, 5, 150]))
        #expect(mask.coversPrompt([0, 1, 2, 3, 4, 5, 6, 7, 150]))
        #expect(mask.coversPrompt([0, 1, 2, 3, 4, 5, 6, 200]))
        #expect(!mask.coversPrompt([-1, 0, 1, 2, 3, 4, 5, 256]))

        let latinPrompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 200]
        let cjkPrompt = [10, 120, 121, 122, 123, 124, 125, 126]
        let cyrillicPrompt = [10, 20, 30, 180, 181, 182, 183, 184]
        #expect(mask.coversPrompt(latinPrompt))
        #expect(!mask.coversPrompt(cjkPrompt))
        #expect(!mask.coversPrompt(cyrillicPrompt))

        let multilingualMask = try DraftShortlistMask(
            keep: try DraftShortlistBuilder.buildPrefixKeepMask(
                vocabSize: 256,
                prefixRows: 96,
                addedTokenIDs: Array(120 ... 126) + [200]
            )
        )
        #expect(multilingualMask.coversPrompt(cjkPrompt))
        #expect(!multilingualMask.coversPrompt(cyrillicPrompt))
    }

    private func assertInvalidShortlistRefusals() {
        #expect(throws: BasaltError.self) { _ = try DraftShortlistMask(keep: []) }
        #expect(throws: BasaltError.self) { _ = try DraftShortlistMask(keep: [false, false, false]) }
        #expect(throws: BasaltError.self) {
            _ = try DraftShortlistBuilder.buildPrefixKeepMask(vocabSize: 8, prefixRows: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try DraftShortlistBuilder.buildTopFrequencyKeepMask(frequencies: [1, 2], topK: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try DraftShortlistBuilder.buildTopFrequencyKeepMask(frequencies: [1, .nan], topK: 1)
        }
        let head = Linear(weight: MLXArray.zeros([8, 16]), bias: nil)
        #expect(throws: BasaltError.self) {
            _ = try DraftShortlistVocabulary(head: head, keep: [true, false, true])
        }
        #expect(throws: BasaltError.self) {
            _ = try DraftShortlistVocabulary(head: head, keep: [Bool](repeating: false, count: 8))
        }
    }
}

extension DraftShortlistVocabularyTests {
    @Test("Dense Linear shortlist head matches sliced full head bit-exactly and maps global argmax IDs", arguments: [false, true])
    func denseLinearShortlistParity(withBias: Bool) throws {
        let vocabSize = 48
        let hiddenDim = 32
        let weight = MLXRandom.normal([vocabSize, hiddenDim], key: MLXRandom.key(withBias ? 1401 : 1402)).asType(.float32)
        let bias: MLXArray? = withBias ? MLXRandom.normal([vocabSize], key: MLXRandom.key(1403)).asType(.float32) : nil
        let fullHead = Linear(weight: weight, bias: bias)
        let keep = (0 ..< vocabSize).map { $0 < 12 || $0 == 31 || $0 == 45 }
        let shortlist = try DraftShortlistBuilder.build(from: fullHead, keep: keep)

        let hidden = MLXRandom.normal([2, 3, hiddenDim], key: MLXRandom.key(1404)).asType(.float32)
        let expected = fullHead(hidden).take(shortlist.shortlistToGlobalArray, axis: -1)
        let actual = shortlist.shortlistLogits(hidden)
        eval(expected, actual)
        assertBitExactFloatEqual(actual, expected)

        let proposed = shortlist.proposeTokenIDs(hidden)
        let localArgMax = MLX.argMax(expected, axis: -1)
        eval(proposed, localArgMax)
        let actualGlobal = proposed.asArray(Int32.self).map { Int($0) }
        let expectedGlobal = localArgMax.asArray(Int32.self).map { shortlist.shortlistToGlobalIDs[Int($0)] }
        #expect(actualGlobal == expectedGlobal)

        let emptyHidden = MLXArray.zeros([1, 0, hiddenDim], dtype: .float32)
        #expect(shortlist.shortlistLogits(emptyHidden).shape == [1, 0, shortlist.shortlistVocabSize])
        #expect(shortlist.proposeTokenIDs(emptyHidden).shape == [1, 0])
        #expect(shortlist.proposeTokenIDList(emptyHidden).isEmpty)
    }

    @Test("QuantizedLinear shortlist head matches sliced full head bit-exactly across affine-4, affine-8, mxfp4, and nvfp4", arguments: [0, 1, 2, 3])
    func quantizedLinearShortlistParity(variant: Int) throws {
        let vocabSize = 48
        let hiddenDim = 64
        let denseWeight = MLXRandom.normal([vocabSize, hiddenDim], key: MLXRandom.key(UInt64(1420 + variant))).asType(.float32)
        let hasBias = variant == 1 || variant == 3
        let bias: MLXArray? = hasBias ? MLXRandom.normal([vocabSize], key: MLXRandom.key(1450)).asType(.float32) : nil
        let (groupSize, bits, mode, globalScale): (Int, Int, QuantizationMode, MLXArray?) = switch variant {
        case 0: (64, 4, .affine, nil)
        case 1: (32, 8, .affine, nil)
        case 2: (32, 4, .mxfp4, nil)
        default: (16, 4, .nvfp4, MLXArray(Float(0.75)))
        }
        let fullHead = QuantizedLinear(
            weight: denseWeight,
            bias: bias,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
        let keep = (0 ..< vocabSize).map { $0 % 3 == 0 || $0 == 47 }
        let shortlist = try DraftShortlistBuilder.build(from: fullHead, keep: keep)

        for rows in [1, 4] {
            let hidden = MLXRandom.normal([rows, hiddenDim], key: MLXRandom.key(UInt64(1460 + rows + variant))).asType(.float32)
            let expected = fullHead(hidden).take(shortlist.shortlistToGlobalArray, axis: -1)
            let actual = shortlist.shortlistLogits(hidden)
            eval(expected, actual)
            assertBitExactFloatEqual(actual, expected)
            #expect(shortlist.proposeTokenIDList(hidden) == expectedGlobalArgmax(expected, shortlist: shortlist))
        }
    }

    @Test("Tied Embedding and QuantizedEmbedding shortlist heads match full asLinear bit-exactly", arguments: [false, true])
    func tiedEmbeddingShortlistParity(quantized: Bool) throws {
        let vocabSize = 36
        let hiddenDim = 32
        let denseWeight = MLXRandom.normal([vocabSize, hiddenDim], key: MLXRandom.key(1470)).asType(.float32)
        let embedding: Embedding = quantized
            ? QuantizedEmbedding(weight: denseWeight, groupSize: 32, bits: 4, mode: .affine)
            : Embedding(weight: denseWeight)
        let host = TiedShortlistHost(embedding: embedding)
        let keep = (0 ..< vocabSize).map { $0 < 10 || $0 == 25 || $0 == 35 }
        let shortlist = try DraftShortlistBuilder.build(fromModel: host, keep: keep)

        let hidden = MLXRandom.normal([1, 3, hiddenDim], key: MLXRandom.key(1471)).asType(.float32)
        let expected = embedding.asLinear(hidden).take(shortlist.shortlistToGlobalArray, axis: -1)
        let actual = shortlist.shortlistLogits(hidden)
        eval(expected, actual)
        assertBitExactFloatEqual(actual, expected)
        #expect(shortlist.proposeTokenIDList(hidden) == expectedGlobalArgmax(expected, shortlist: shortlist))
    }
}

extension DraftShortlistVocabularyTests {
    @Test("TinyModel.make(.qwen3Small) #228 dense and QuantizedLinear shortlist heads match full lm_head bit-exactly", arguments: [false, true])
    func tinyModelQwen3SmallShortlistParity(quantized: Bool) throws {
        let targetModel = try TinyModel.make(.qwen3Small)
        let draftModel = try TinyModel.make(.qwen3Small)
        if quantized {
            MLXNN.quantize(model: targetModel, groupSize: 32, bits: 4, mode: .affine)
            MLXNN.quantize(model: draftModel, groupSize: 32, bits: 4, mode: .affine)
            eval(targetModel as Module)
            eval(draftModel as Module)
        }

        let shortlist = try DraftShortlistBuilder.build(
            fromModel: targetModel,
            prefixRows: 96,
            addedTokenIDs: [200, 255]
        )
        #expect(shortlist.fullVocabSize == 256)
        #expect(shortlist.shortlistVocabSize == 98)
        if quantized {
            #expect(shortlist.draftHead is QuantizedLinear)
        }

        draftModel.update(modules: ModuleChildren.unflattened([("lm_head", shortlist.draftHead)]))
        draftModel.invalidateCompiledTraces()

        let tokens = MLXArray([Int32(1), Int32(4), Int32(200), Int32(9)]).reshaped(1, 4)
        let fullLogits = targetModel(tokens, cache: nil)
        let draftLogits = draftModel(tokens, cache: nil)
        let expectedSlice = fullLogits.take(shortlist.shortlistToGlobalArray, axis: -1)
        eval(fullLogits, draftLogits, expectedSlice)
        assertBitExactFloatEqual(draftLogits, expectedSlice)

        let hidden = MLXRandom.normal([1, 3, 64], key: MLXRandom.key(1480)).asType(.float32)
        let targetHead = try #require(targetModel.namedModules().first(where: { $0.0 == "lm_head" })?.1 as? Linear)
        let headSlice = targetHead(hidden).take(shortlist.shortlistToGlobalArray, axis: -1)
        let directDraft = shortlist.shortlistLogits(hidden)
        eval(headSlice, directDraft)
        assertBitExactFloatEqual(directDraft, headSlice)
    }

    @Test("verifyAgainstFullTarget guarantees 100% lossless recovery on out-of-shortlist tokens and rejects truncated target logits")
    func targetVerificationLosslessnessAndGuard() throws {
        let fullHead = Linear(weight: MLXRandom.normal([256, 64], key: MLXRandom.key(1490)).asType(.float32), bias: nil)
        let shortlist = try DraftShortlistBuilder.build(from: fullHead, prefixRows: 96, addedTokenIDs: [200])

        var partialRow0 = [Float](repeating: -10, count: 256)
        partialRow0[5] = 20
        var partialRow1 = [Float](repeating: -10, count: 256)
        partialRow1[210] = 25
        var partialRow2 = [Float](repeating: -10, count: 256)
        partialRow2[12] = 15
        let partialTargetLogits = MLXArray(partialRow0 + partialRow1 + partialRow2).reshaped(1, 3, 256)

        let partial = try shortlist.verifyAgainstFullTarget(draftTokens: [5, 7], fullTargetLogits: partialTargetLogits)
        #expect(partial.acceptedDraftCount == 1)
        #expect(partial.emittedTokens == [5, 210])
        #expect(partial.cacheTrimCount == 1)
        #expect(!shortlist.mask.contains(globalTokenID: 210))

        var bonusRow0 = [Float](repeating: -10, count: 256)
        bonusRow0[5] = 20
        var bonusRow1 = [Float](repeating: -10, count: 256)
        bonusRow1[200] = 22
        var bonusRow2 = [Float](repeating: -10, count: 256)
        bonusRow2[240] = 30
        let bonusTargetLogits = MLXArray(bonusRow0 + bonusRow1 + bonusRow2).reshaped(1, 3, 256)

        let bonus = try shortlist.verifyAgainstFullTarget(draftTokens: [5, 200], fullTargetLogits: bonusTargetLogits)
        #expect(bonus.acceptedDraftCount == 2)
        #expect(bonus.emittedTokens == [5, 200, 240])
        #expect(bonus.cacheTrimCount == 0)

        let truncatedLogits = MLXArray.zeros([1, 3, shortlist.shortlistVocabSize], dtype: .float32)
        #expect(throws: BasaltError.self) {
            _ = try shortlist.verifyAgainstFullTarget(draftTokens: [5, 200], fullTargetLogits: truncatedLogits)
        }
        let tooFewRows = MLXArray.zeros([1, 2, 256], dtype: .float32)
        #expect(throws: BasaltError.self) {
            _ = try shortlist.verifyAgainstFullTarget(draftTokens: [5, 200], fullTargetLogits: tooFewRows)
        }

        let targetModel = try TinyModel.make(.qwen3Small)
        let targetHead = try #require(targetModel.namedModules().first(where: { $0.0 == "lm_head" })?.1 as? Linear)
        let qwenShortlist = try DraftShortlistBuilder.build(fromModel: targetModel, prefixRows: 96)
        let hidden = MLXRandom.normal([1, 3, 64], key: MLXRandom.key(1495)).asType(.float32)
        let drafted = qwenShortlist.proposeTokenIDList(hidden[0..., ..<2, 0...])
        let verified = try qwenShortlist.verifyAgainstFullTarget(
            draftTokens: drafted,
            hiddenStates: hidden,
            fullTargetHead: targetHead
        )
        let expected = DFlashVerifier.verifyGreedy(draftTokens: drafted, targetLogits: targetHead(hidden))
        #expect(verified == expected)

        let freqs = (0 ..< 256).map { Double(256 - $0) }
        let freqShortlist = try DraftShortlistBuilder.build(
            from: targetHead,
            frequencies: freqs,
            topK: 32,
            requiredTokenIDs: [250]
        )
        #expect(freqShortlist.shortlistVocabSize == 33)
        #expect(freqShortlist.mask.contains(globalTokenID: 250))
    }

    private func expectedGlobalArgmax(_ shortlistLogits: MLXArray, shortlist: DraftShortlistVocabulary) -> [Int] {
        let local = MLX.argMax(shortlistLogits, axis: -1)
        eval(local)
        return local.asArray(Int32.self).map { shortlist.shortlistToGlobalIDs[Int($0)] }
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
}
