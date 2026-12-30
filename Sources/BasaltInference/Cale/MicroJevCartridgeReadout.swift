import BasaltCore
import Foundation
import MLXLMCommon

extension MicroJevCartridge {
    package func inputTokens(
        for input: String, tokenizer: any Tokenizer, vocabularySize: Int
    ) throws(BasaltError) -> [Int] {
        for (choice, id) in zip(choices, choiceTokenIDs) {
            guard id < vocabularySize, tokenizer.encode(text: choice, addSpecialTokens: false).first == id else {
                throw .modelConfigurationInvalid(path: "tokenizer", reason: "Micro-Jev choice token mismatch")
            }
        }
        let base: [Int]
        do {
            base = try tokenizer.applyChatTemplate(
                messages: [["role": "user", "content": prompt(input)]], tools: nil, additionalContext: nil
            )
        } catch {
            throw .modelConfigurationInvalid(path: "tokenizer", reason: "Micro-Jev requires the matching chat template")
        }
        guard !base.isEmpty, let open = tokenizer.convertTokenToId("<think>"),
              let close = tokenizer.convertTokenToId("</think>"), open != close else {
            throw .modelConfigurationInvalid(path: "tokenizer", reason: "Micro-Jev requires reasoning delimiters")
        }
        let tokens = try Self.finishTemplate(base, open: open, close: close, newline: tokenizer.encode(text: "\n", addSpecialTokens: false))
        guard tokens.allSatisfy({ (0 ..< vocabularySize).contains($0) && Int32(exactly: $0) != nil }) else {
            throw .modelConfigurationInvalid(path: "tokenizer", reason: "Micro-Jev prompt token outside vocabulary")
        }
        return tokens
    }

    package static func finishTemplate(_ base: [Int], open: Int, close: Int, newline: [Int]) throws(BasaltError) -> [Int] {
        guard !newline.isEmpty else {
            throw .modelConfigurationInvalid(path: "tokenizer", reason: "Micro-Jev requires a newline token")
        }
        let suffix = [open] + newline + [close] + newline
        if base.suffix(suffix.count).elementsEqual(suffix) { return base }
        if base.last == open { return base + newline + [close] + newline }
        if base.suffix(2).elementsEqual([open, close]) { return base + newline }
        if base.suffix(1 + newline.count).elementsEqual([open] + newline) { return base + [close] + newline }
        return base + suffix
    }
}
