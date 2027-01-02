import BasaltCore
import Foundation
import MLXLMCommon

struct CalePackTokenizer: MLXLMCommon.Tokenizer {
    private struct Configuration: Decodable {
        struct Added: Decodable {
            let content: String
            let special: Bool
        }

        let tokenizer_class: String
        let pretokenize_regex: String
        let added_tokens_decoder: [String: Added]
        let eos_token: String
        let add_bos_token: Bool
        let add_prefix_space: Bool
    }

    static let pattern = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
    private static let reserved = 276
    private let ranks: CalePackTokenizerRanks
    private let splitter: NSRegularExpression
    private let added: [String]
    private let hidden: Set<Int>
    private let start: Int
    private let end: Int
    private let think: Int
    private let close: Int

    var bosToken: String? { nil }
    var eosToken: String? { "<|im_end|>" }
    var unknownToken: String? { nil }

    init(model: Data, configuration: Data, vocabularySize: Int) throws(BasaltError) {
        guard vocabularySize > Self.reserved, configuration.count <= 1024 * 1024,
              let cfg = try? JSONDecoder().decode(Configuration.self, from: configuration),
              cfg.tokenizer_class == "Qwen4Tokenizer", cfg.pretokenize_regex == Self.pattern,
              !cfg.add_bos_token, !cfg.add_prefix_space, cfg.eos_token == "<|im_end|>",
              let pattern = try? NSRegularExpression(pattern: Self.pattern) else { throw Self.invalid }
        let count = vocabularySize - Self.reserved
        ranks = try CalePackTokenizerRanks(data: model, requiredCount: count)
        var controls = (count ..< vocabularySize).map { "<|reserved_token_\($0)|>" }
        var excluded = Set(count ..< vocabularySize)
        for (key, token) in cfg.added_tokens_decoder {
            guard let id = Int(key), key == String(id), excluded.contains(id),
                  token.content.hasPrefix("<"), token.content.hasSuffix(">"),
                  token.content.utf8.count <= 128 else { throw Self.invalid }
            controls[id - count] = token.content
            if !token.special { excluded.remove(id) }
        }
        let required = [0: "<|endoftext|>", 1: "<|im_start|>", 2: "<|im_end|>", 24: "<think>", 25: "</think>"]
        guard Set(controls).count == Self.reserved,
              required.allSatisfy({ controls[$0.key] == $0.value && excluded.contains(count + $0.key) }) else {
            throw Self.invalid
        }
        splitter = pattern
        added = controls
        hidden = excluded
        start = count + 1
        end = count + 2
        think = count + 24
        close = count + 25
    }

    private static var invalid: BasaltError {
        .modelConfigurationInvalid(path: "tokenizer_config.json", reason: "cale: incompatible Qwen4 tokenizer")
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        let input = text as NSString
        var result = [Int]()
        let full = NSRange(location: 0, length: input.length)
        for match in splitter.matches(in: text, range: full) {
            ranks.append(input.substring(with: match.range), to: &result)
        }
        return result
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        var data = Data()
        for id in tokenIds {
            if let bytes = ranks.bytes(id) {
                data.append(bytes)
            } else if id >= ranks.count, added.indices.contains(id - ranks.count) {
                if !skipSpecialTokens || !hidden.contains(id) {
                    data.append(contentsOf: added[id - ranks.count].utf8)
                }
            } else {
                data.append(contentsOf: "�".utf8)
            }
        }
        return String(decoding: data, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        if let offset = added.firstIndex(of: token) { return ranks.count + offset }
        var data = Data()
        for scalar in token.unicodeScalars {
            guard let byte = Self.toByte[scalar] else { return nil }
            data.append(byte)
        }
        return ranks.id(data)
    }

    func convertIdToToken(_ id: Int) -> String? {
        if let bytes = ranks.bytes(id) {
            var result = String.UnicodeScalarView()
            for byte in bytes { result.append(Self.toScalar[Int(byte)]) }
            return String(result)
        }
        guard id >= ranks.count, added.indices.contains(id - ranks.count) else { return nil }
        return added[id - ranks.count]
    }

    private static let toScalar: [Unicode.Scalar] = {
        var next = 256
        return (0 ... 255).map { byte in
            switch byte {
            case 33 ... 126, 161 ... 172, 174 ... 255: return Unicode.Scalar(UInt8(byte))
            default:
                defer { next += 1 }
                return Unicode.Scalar(next) ?? "\u{FFFD}"
            }
        }
    }()

    private static let toByte = Dictionary(uniqueKeysWithValues: zip(toScalar, UInt8.min ... UInt8.max))
}

extension CalePackTokenizer {
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        guard !messages.isEmpty, tools?.isEmpty != false else { throw Self.unsupported }
        let effort = try Self.effort(in: additionalContext)
        var tokens = [start] + encode(text: "system\n", addSpecialTokens: false)
        tokens += encode(text: "Reasoning effort is set to \(effort).", addSpecialTokens: false)
        let terminator = [end] + encode(text: "\n", addSpecialTokens: false)
        tokens += terminator
        let strip = additionalContext?["preserve_thinking"] as? Bool == false
        let lastUser = messages.lastIndex { $0["role"] as? String == "user" } ?? -1
        for (index, message) in messages.enumerated() {
            guard let raw = message["role"] as? String, let text = message["content"] as? String,
                  message["tool_calls"] == nil else { throw Self.unsupported }
            let role = raw == "developer" ? "system" : raw
            guard ["user", "system", "assistant"].contains(role) else { throw Self.unsupported }
            tokens.append(start)
            tokens += encode(text: role + "\n", addSpecialTokens: false)
            if role == "assistant" {
                let rawReasoning = message["reasoning_content"] ?? message["reasoning"] ?? ""
                guard let reasoning = rawReasoning as? String else { throw Self.unsupported }
                tokens.append(think)
                if !strip || index >= lastUser {
                    tokens += encode(text: reasoning.trimmingCharacters(in: .whitespacesAndNewlines), addSpecialTokens: false)
                }
                tokens.append(close)
                tokens += encode(text: text.trimmingCharacters(in: .whitespacesAndNewlines), addSpecialTokens: false)
            } else {
                tokens += encode(text: text, addSpecialTokens: false)
            }
            tokens += terminator
        }
        tokens.append(start)
        tokens += encode(text: "assistant\n", addSpecialTokens: false)
        tokens.append(think)
        if effort == "off" { tokens.append(close) }
        return tokens
    }

    private static func effort(in context: [String: any Sendable]?) throws -> String {
        let enabled = context?["enable_thinking"] as? Bool
        let defaultLevel = enabled == false ? "off" : "high"
        let requested = context?["reasoning_effort"] as? String ?? defaultLevel
        let effort = ["medium": "high", "none": "off"][requested] ?? requested
        guard ["off", "low", "high", "xhigh"].contains(effort), enabled == nil || enabled == (effort != "off") else {
            throw BasaltError.inferenceError("Invalid Qwen4 reasoning settings")
        }
        return effort
    }

    private static var unsupported: BasaltError {
        .inferenceError("CALE cartridge packs require text-only Qwen4 messages without tools")
    }
}
