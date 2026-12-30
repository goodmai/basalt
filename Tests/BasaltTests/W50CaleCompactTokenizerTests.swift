import BasaltCore
import Foundation
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("CALE compact tokenizer (#1816)")
struct W50CaleCompactTokenizerTests {
    private static let kept = Set(0 ... 257).union([260])

    private static func writeDonor(at root: URL) throws {
        let symbols = Array(33 ... 126) + Array(161 ... 172) + Array(174 ... 323)
        let alphabet = symbols.compactMap { Unicode.Scalar($0).map(String.init) }
        let pieces = alphabet + ["ab", "abc", "abcd", "Ã©"]
        let vocab = Dictionary(uniqueKeysWithValues: pieces.enumerated().map { ($1, $0) })
        let json: [String: Any] = [
            "version": "1.0",
            "model": ["type": "BPE", "vocab": vocab, "merges": ["a b", "ab c", "abc d", "Ã ©"]],
            "pre_tokenizer": ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true],
            "decoder": ["type": "ByteLevel"],
            "added_tokens": [[
                "id": 260, "content": "<|mark|>", "special": true, "normalized": false,
                "single_word": false, "lstrip": false, "rstrip": false,
            ]],
        ]
        let config = ["tokenizer_class": "PreTrainedTokenizerFast", "chat_template": "<|mark|>{{ messages[0]['content'] }}"]
        try JSONSerialization.data(withJSONObject: json).write(to: root.appending(component: "tokenizer.json"))
        try JSONSerialization.data(withJSONObject: config).write(to: root.appending(component: "tokenizer_config.json"))
    }

    private static func tokenizer() async throws -> CaleCompactTokenizer {
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeDonor(at: root)
        let added = try CaleNativeLoader.checkDonorFiles(in: root)
        let donor = try await DefaultTokenizerLoader().load(from: root)
        return try CaleCompactTokenizer(base: donor, kept: kept, added: added, path: root.path)
    }

    @Test("Missing donor merges expand by longest kept prefix, including split UTF-8 bytes")
    func roundTrips() async throws {
        let tokenizer = try await Self.tokenizer()
        #expect(tokenizer.base.encode(text: "abcd", addSpecialTokens: false) == [258])
        #expect(tokenizer.encode(text: "abcd", addSpecialTokens: false) == [257, 67])
        #expect(try tokenizer.expanded([256, 66, 260]) == [256, 66, 260])
        #expect(tokenizer.base.encode(text: "é", addSpecialTokens: false) == [259])
        #expect(tokenizer.encode(text: "é", addSpecialTokens: false) == [127, 102])
        for prompt in ["abcd", "é", "is_prime(n)", "Барселона", "星星", "👩🏼‍🔬"] {
            let ids = tokenizer.encode(text: prompt, addSpecialTokens: false)
            try #require(!ids.isEmpty && Self.kept.isSuperset(of: ids))
            #expect(tokenizer.decode(tokenIds: ids, skipSpecialTokens: false).utf8.elementsEqual(prompt.utf8))
        }
        let messages: [[String: any Sendable]] = [["role": "user", "content": "abcd"]]
        let chat = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        #expect(chat == [260, 257, 67])
    }

    @Test("An incompatible donor cannot silently alias tokens to embedding row zero")
    func invalidDonor() async throws {
        let tokenizer = try await Self.tokenizer()
        for id in [42, 260] {
            #expect(throws: BasaltError.self) {
                try CaleCompactTokenizer(base: tokenizer.base, kept: Self.kept.subtracting([id]), added: [260], path: "donor")
            }
        }
        let bad = Data(#"{"model":{"type":"BPE"},"decoder":{"type":"Metaspace"},"added_tokens":[]}"#.utf8)
        #expect(throws: BasaltError.self) { try CaleCompactTokenizer.addedIDs(bad, path: "donor") }
        #expect(throws: BasaltError.self) { try tokenizer.expanded([256, 1000]) }
    }
}
