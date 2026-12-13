import Darwin
import Foundation

public struct DiscoveredControlToken: Sendable, Equatable, Hashable, Codable {
    public let token: String
    public let tokenId: Int?
    public let isSpecial: Bool

    public init(token: String, tokenId: Int? = nil, isSpecial: Bool = true) {
        self.token = token
        self.tokenId = tokenId
        self.isSpecial = isSpecial
    }

    enum CodingKeys: String, CodingKey {
        case token
        case tokenId = "token_id"
        case isSpecial = "is_special"
    }
}

public enum TokenizerControlTokenExtractor {
    public static let maxFileBytes = 16_777_216

    private static let namedSpecialKeys = [
        "bos_token", "eos_token", "pad_token", "unk_token",
        "sep_token", "cls_token", "mask_token",
    ]

    public static func loadValidatedFile(
        _ fileName: String,
        in modelDirectory: URL,
        maxBytes: Int = maxFileBytes
    ) throws(BasaltError) -> Data? {
        guard !fileName.isEmpty, !fileName.contains("/"), !fileName.contains("\0"), fileName != "..", fileName != "." else {
            throw .modelConfigurationInvalid(path: fileName, reason: "invalid tokenizer metadata filename")
        }
        let fileURL = modelDirectory.appendingPathComponent(fileName)
        var st = stat()
        if Darwin.lstat(fileURL.path, &st) != 0 {
            if errno == ENOENT || errno == ENOTDIR {
                return nil
            }
            throw .modelConfigurationInvalid(path: fileURL.path, reason: String(cString: strerror(errno)))
        }
        let data = try HubPathContainment.readContainedFile(fileURL, under: modelDirectory, maxBytes: maxBytes)
        guard data.count <= maxBytes else {
            throw .modelConfigurationInvalid(path: fileURL.path, reason: "config file exceeds \(maxBytes) byte limit")
        }
        return data
    }

    public static func extractStrict(
        from modelDirectory: URL,
        maxBytes: Int = maxFileBytes
    ) throws(BasaltError) -> [DiscoveredControlToken] {
        var collected: [DiscoveredControlToken] = []
        if let configData = try loadValidatedFile("tokenizer_config.json", in: modelDirectory, maxBytes: maxBytes) {
            collected.append(contentsOf: parseTokenizerConfig(configData))
        }
        if let mapData = try loadValidatedFile("special_tokens_map.json", in: modelDirectory, maxBytes: maxBytes) {
            collected.append(contentsOf: parseSpecialTokensMap(mapData))
        }
        if let tokData = try loadValidatedFile("tokenizer.json", in: modelDirectory, maxBytes: maxBytes) {
            collected.append(contentsOf: parseTokenizerJSON(tokData))
        }
        return deduplicate(collected)
    }

    public static func extract(
        from modelDirectory: URL,
        maxBytes: Int = maxFileBytes
    ) -> [DiscoveredControlToken] {
        var collected: [DiscoveredControlToken] = []
        if let configData = try? loadValidatedFile("tokenizer_config.json", in: modelDirectory, maxBytes: maxBytes) {
            collected.append(contentsOf: parseTokenizerConfig(configData))
        }
        if let mapData = try? loadValidatedFile("special_tokens_map.json", in: modelDirectory, maxBytes: maxBytes) {
            collected.append(contentsOf: parseSpecialTokensMap(mapData))
        }
        if let tokData = try? loadValidatedFile("tokenizer.json", in: modelDirectory, maxBytes: maxBytes) {
            collected.append(contentsOf: parseTokenizerJSON(tokData))
        }
        return deduplicate(collected)
    }

    public static func readConfigModelType(in modelDirectory: URL) -> String? {
        guard let data = try? loadValidatedFile("config.json", in: modelDirectory),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return object["model_type"] as? String
    }

    public static func parseTokenizerConfig(_ data: Data) -> [DiscoveredControlToken] {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return []
        }
        var discovered: [DiscoveredControlToken] = []
        if let decoder = object["added_tokens_decoder"] as? [String: Any] {
            for (rawId, rawEntry) in decoder {
                guard let entry = rawEntry as? [String: Any],
                      (entry["special"] as? Bool) == true,
                      let content = entry["content"] as? String,
                      !content.isEmpty else {
                    continue
                }
                discovered.append(DiscoveredControlToken(token: content, tokenId: Int(rawId), isSpecial: true))
            }
        }
        discovered.append(contentsOf: extractNamedSpecialTokens(from: object))
        return deduplicate(discovered)
    }

    public static func parseSpecialTokensMap(_ data: Data) -> [DiscoveredControlToken] {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return []
        }
        return deduplicate(extractNamedSpecialTokens(from: object))
    }

    public static func parseTokenizerJSON(_ data: Data) -> [DiscoveredControlToken] {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let added = object["added_tokens"] as? [[String: Any]] else {
            return []
        }
        var discovered: [DiscoveredControlToken] = []
        for entry in added {
            guard let content = entry["content"] as? String, !content.isEmpty else { continue }
            let isSpecial = (entry["special"] as? Bool) ?? false
            guard isSpecial || ControlTokenCatalog.normalizedMarkup(content) != nil else { continue }
            let tokenId = entry["id"] as? Int
            discovered.append(DiscoveredControlToken(token: content, tokenId: tokenId, isSpecial: isSpecial))
        }
        return deduplicate(discovered)
    }

    private static func extractNamedSpecialTokens(from object: [String: Any]) -> [DiscoveredControlToken] {
        var result: [DiscoveredControlToken] = []
        for key in namedSpecialKeys {
            if let token = extractTokenString(from: object[key]) {
                result.append(DiscoveredControlToken(token: token, tokenId: nil, isSpecial: true))
            }
        }
        if let additional = object["additional_special_tokens"] as? [Any] {
            for item in additional {
                if let token = extractTokenString(from: item) {
                    result.append(DiscoveredControlToken(token: token, tokenId: nil, isSpecial: true))
                }
            }
        }
        return result
    }

    private static func extractTokenString(from value: Any?) -> String? {
        if let text = value as? String {
            return text.isEmpty ? nil : text
        }
        if let dict = value as? [String: Any], let content = dict["content"] as? String {
            return content.isEmpty ? nil : content
        }
        return nil
    }

    private static func deduplicate(_ items: [DiscoveredControlToken]) -> [DiscoveredControlToken] {
        var byToken: [String: DiscoveredControlToken] = [:]
        for item in items {
            guard let normalized = ControlTokenCatalog.normalizedMarkup(item.token) else { continue }
            if let existing = byToken[normalized] {
                let bestId = existing.tokenId ?? item.tokenId
                let bestSpecial = existing.isSpecial || item.isSpecial
                byToken[normalized] = DiscoveredControlToken(token: normalized, tokenId: bestId, isSpecial: bestSpecial)
            } else {
                byToken[normalized] = DiscoveredControlToken(token: normalized, tokenId: item.tokenId, isSpecial: item.isSpecial)
            }
        }
        return byToken.values.sorted { lhs, rhs in
            if lhs.token.count != rhs.token.count {
                return lhs.token.count > rhs.token.count
            }
            return lhs.token < rhs.token
        }
    }
}
