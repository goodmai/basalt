import Foundation
import Testing
@testable import BasaltInference

@Suite("Mirai tokenizer_config.json synthesis")
struct UzuMiraiTokenizerConfigTests {
    private static func makeFixture(addedTokens: [[String: Any]], codec: [String: Any], existingConfig: [String: Any]? = nil) throws -> (source: URL, output: URL) {
        let root = FileManager.default.temporaryDirectory.appending(component: "mirai-tok-\(UUID().uuidString)")
        let source = root.appending(component: "src")
        let output = root.appending(component: "out")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let cfgData = try JSONSerialization.data(withJSONObject: ["token_codec_config": codec])
        try cfgData.write(to: source.appending(component: "config.json"))
        let tokData = try JSONSerialization.data(withJSONObject: ["added_tokens": addedTokens])
        try tokData.write(to: output.appending(component: "tokenizer.json"))
        if let existingConfig {
            let existing = try JSONSerialization.data(withJSONObject: existingConfig)
            try existing.write(to: output.appending(component: "tokenizer_config.json"))
        }
        return (source, output)
    }

    private static func readJSON(at url: URL) throws -> [String: Any] {
        let data = try Data(contentsOf: url)
        return try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    @Test("Dedicated <|pad|> wins regardless of added_tokens order", arguments: [false, true])
    func dedicatedPadBeatsOrder(reversed: Bool) throws {
        let base: [[String: Any]] = [
            ["id": 2, "content": "<|endoftext|>", "special": true],
            ["id": 0, "content": "<|pad|>", "special": true],
        ]
        let tokens = reversed ? Array(base.reversed()) : base
        let (src, out) = try Self.makeFixture(addedTokens: tokens, codec: ["eos_token": "<|im_end|>"])
        defer { try? FileManager.default.removeItem(at: src.deletingLastPathComponent()) }
        try UzuCheckpointReader.synthesizeTokenizerConfigIfMissing(from: src, to: out)
        let cfg = try Self.readJSON(at: out.appending(component: "tokenizer_config.json"))
        #expect(cfg["pad_token"] as? String == "<|pad|>")
        #expect(cfg["eos_token"] as? String == "<|im_end|>")
    }

    @Test("Explicit codec pad_token overrides <|pad|> and <|endoftext|>")
    func explicitCodecPadWins() throws {
        let tokens: [[String: Any]] = [
            ["id": 0, "content": "<|pad|>", "special": true],
            ["id": 2, "content": "<|endoftext|>", "special": true],
            ["id": 9, "content": "<|custom_pad|>", "special": true],
        ]
        let (src, out) = try Self.makeFixture(addedTokens: tokens, codec: ["pad_token": "<|custom_pad|>", "eos_token": "<|im_end|>"])
        defer { try? FileManager.default.removeItem(at: src.deletingLastPathComponent()) }
        try UzuCheckpointReader.synthesizeTokenizerConfigIfMissing(from: src, to: out)
        let cfg = try Self.readJSON(at: out.appending(component: "tokenizer_config.json"))
        #expect(cfg["pad_token"] as? String == "<|custom_pad|>")
    }

    @Test("Fallback uses <|endoftext|> before eos_token when <|pad|> is absent")
    func endOfTextFallbackBeforeEOS() throws {
        let tokens: [[String: Any]] = [["id": 2, "content": "<|endoftext|>", "special": true]]
        let (src, out) = try Self.makeFixture(addedTokens: tokens, codec: ["eos_token": "<|im_end|>"])
        defer { try? FileManager.default.removeItem(at: src.deletingLastPathComponent()) }
        try UzuCheckpointReader.synthesizeTokenizerConfigIfMissing(from: src, to: out)
        let cfg = try Self.readJSON(at: out.appending(component: "tokenizer_config.json"))
        #expect(cfg["pad_token"] as? String == "<|endoftext|>")
    }

    @Test("Existing tokenizer_config.json is preserved untouched")
    func preservesExistingTokenizerConfig() throws {
        let tokens: [[String: Any]] = [["id": 0, "content": "<|pad|>", "special": true]]
        let (src, out) = try Self.makeFixture(
            addedTokens: tokens,
            codec: ["pad_token": "<|override|>", "eos_token": "<|im_end|>"],
            existingConfig: ["pad_token": "<|keep_me|>"]
        )
        defer { try? FileManager.default.removeItem(at: src.deletingLastPathComponent()) }
        try UzuCheckpointReader.synthesizeTokenizerConfigIfMissing(from: src, to: out)
        let cfg = try Self.readJSON(at: out.appending(component: "tokenizer_config.json"))
        #expect(cfg["pad_token"] as? String == "<|keep_me|>")
    }
}
