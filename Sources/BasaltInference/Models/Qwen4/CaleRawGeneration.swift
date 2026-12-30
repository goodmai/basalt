import BasaltCore
import Foundation
import Hub
import MLX
import Tokenizers

struct CaleRawVocabulary {
    let tokenizer: TokenizerBridge
    private let retained: [Int: Int]
    private let pieces: [[UInt32]: Int]
    private let longest: Int

    init(donor: URL, layout: CaleRawCoreLayout) throws {
        let data = try CaleNativeLoader.donorData(at: donor)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [NSString: Any] else {
            throw BasaltError.modelConfigurationInvalid(path: donor.path, reason: "Missing Qwen4 tokenizer data")
        }
        let config: Config = ["tokenizer_class": "PreTrainedTokenizer", "eos_token": "<|endoftext|>"]
        let source = try PreTrainedTokenizer(tokenizerConfig: config, tokenizerData: MLXInferenceEngine.compatibleRegexes(in: Config(json)))
        let tokenizer = TokenizerBridge(source)
        var retained: [Int: Int] = [:], pieces: [[UInt32]: Int] = [:]
        var longest = 0
        for (slot, id) in layout.compactToOriginal.enumerated() {
            guard let token = tokenizer.convertIdToToken(id), !token.isEmpty, retained.updateValue(slot, forKey: id) == nil else {
                throw BasaltError.inferenceError("Invalid retained Qwen4 token \(id)")
            }
            if id >= 248_044 { continue }
            let symbols = token.unicodeScalars.map(\.value)
            pieces[symbols] = slot
            longest = max(longest, symbols.count)
        }
        guard (0 ..< 256).allSatisfy(retained.keys.contains), (248_044 ... 248_076).allSatisfy(retained.keys.contains) else {
            throw BasaltError.inferenceError("Cale requires all byte tokens and special tokens")
        }
        self.tokenizer = tokenizer
        self.retained = retained
        self.pieces = pieces
        self.longest = longest
    }

    func compact(_ ids: [Int], limit: Int) throws(BasaltError) -> [Int] {
        var result: [Int] = []
        for id in ids {
            if let slot = retained[id] {
                result.append(slot)
            } else {
                guard (0 ..< 248_044).contains(id), let token = tokenizer.convertIdToToken(id), !token.isEmpty else {
                    throw .inferenceError("Unknown Qwen4 donor ID \(id)")
                }
                let bytes = token.unicodeScalars.map(\.value)
                var i = 0
                while i < bytes.count {
                    var j = min(i + longest, bytes.count)
                    while j > i && pieces[Array(bytes[i ..< j])] == nil { j -= 1 }
                    guard j > i, let slot = pieces[Array(bytes[i ..< j])] else { throw .inferenceError("Unmapped Qwen4 byte token") }
                    result.append(slot)
                    i = j
                }
            }
            guard result.count <= limit else { throw .inferenceError("Expanded Cale prompt and output exceed 2048 compact positions") }
        }
        return result
    }
}

package struct CaleRawGeneration: Encodable, Sendable {
    package let text: String
    let promptIDs, compactPromptIDs, generatedIDs: [Int]
    let stopID: Int?
    let prefillSeconds, decodeSeconds: Double
    let decodeSteps: Int

    package static func generate(at directory: URL, donor: URL, prompt: String, maxTokens: Int) throws -> Self {
        guard (1 ..< CaleRawCoreModel.contextLimit).contains(maxTokens), !prompt.isEmpty, prompt.utf8.count <= 65_536 else {
            throw BasaltError.inferenceError("Provide a nonempty raw prompt up to 64 KiB and 1...2047 output tokens")
        }
        let layout = try CaleNativeLoader.inspectRaw3B(at: directory)
        let vocab = try CaleRawVocabulary(donor: donor, layout: layout)
        let ids = vocab.tokenizer.encode(text: prompt, addSpecialTokens: false)
        let input = try vocab.compact(ids, limit: CaleRawCoreModel.contextLimit - maxTokens)
        guard !input.isEmpty else { throw BasaltError.inferenceError("Empty Cale prompt") }
        var model = try withError { try CaleRawCoreModel(at: directory) }
        guard model.layout == layout else { throw BasaltError.inferenceError("Cale layout changed during load") }
        let start = ProcessInfo.processInfo.systemUptime
        let vocabularySize = layout.compactToOriginal.count
        var token = try next(vocabularySize: vocabularySize) { try model.forward(input, lastOnly: true) }
        let first = ProcessInfo.processInfo.systemUptime
        var generated: [Int] = [], stop: Int?, steps = 0
        while generated.count < maxTokens {
            let id = layout.compactToOriginal[token]
            if id == 248_044 || id == 248_046 { stop = id; break }
            generated.append(id)
            if generated.count == maxTokens { break }
            let previous = token
            token = try next(vocabularySize: vocabularySize) { try model.forward([previous], lastOnly: true) }
            steps += 1
        }
        let end = ProcessInfo.processInfo.systemUptime
        return Self(text: vocab.tokenizer.decode(tokenIds: generated, skipSpecialTokens: false), promptIDs: ids,
                    compactPromptIDs: input, generatedIDs: generated, stopID: stop,
                    prefillSeconds: first - start, decodeSeconds: end - first, decodeSteps: steps)
    }

    static func next(vocabularySize: Int, forward: () throws -> MLXArray) throws -> Int {
        try withError { errors in
            let logits = try forward()
            try errors.check()
            guard vocabularySize > 0, logits.shape == [1, vocabularySize] else {
                throw BasaltError.inferenceError("Invalid Cale logits shape")
            }
            let selected = MLX.where(isFinite(logits).all(), logits.argMax().asType(.int32), -1)
            try errors.check()
            try checkedEval(selected)
            let result = selected.item(Int.self)
            guard (0 ..< vocabularySize).contains(result) else {
                throw BasaltError.inferenceError("Non-finite Cale logits or invalid token")
            }
            return result
        }
    }
}
