import CryptoKit
import Foundation

public struct CanonicalCacheMessage: Sendable, Equatable {
    public let role: String
    public let text: String
    public let imageDigests: [String]
    public let audioDigests: [String]
    public let toolCallId: String?

    public init(
        role: String,
        text: String,
        imageDigests: [String] = [],
        audioDigests: [String] = [],
        toolCallId: String? = nil
    ) {
        self.role = role.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.text = text
        self.imageDigests = imageDigests
        self.audioDigests = audioDigests
        self.toolCallId = toolCallId
    }

    public init(from input: ChatMessageInput) {
        self.init(
            role: input.role.rawValue,
            text: input.text,
            imageDigests: input.images.map(\.digest),
            audioDigests: input.audios.map(\.digest),
            toolCallId: input.toolCallId
        )
    }
}

public enum CanonicalPromptCacheHash {
    public static func normalizeContent(rawJSON: Any?) -> String {
        if let plain = rawJSON as? String {
            return plain
        }
        if let blocks = rawJSON as? [[String: Any]] {
            let textParts = blocks.compactMap { block -> String? in
                let kind = (block["type"] as? String)?.lowercased()
                guard kind == nil || kind == "text" || kind == "input_text" || kind == "output_text" else {
                    return nil
                }
                return block["text"] as? String
            }
            if textParts.count == 1 { return textParts[0] }
            return textParts.joined(separator: "\n")
        }
        return ""
    }

    public static func hash(
        messages: [CanonicalCacheMessage],
        modelId: String,
        adapterSHA: String? = nil
    ) -> String {
        var hasher = SHA256()
        feedString("v1", into: &hasher)
        feedString(modelId, into: &hasher)
        feedString(adapterSHA ?? "", into: &hasher)
        for msg in messages {
            feedString(msg.role, into: &hasher)
            feedString(msg.text, into: &hasher)
            feedString(msg.toolCallId ?? "", into: &hasher)
            for digest in msg.imageDigests { feedString("img:\(digest)", into: &hasher) }
            for digest in msg.audioDigests { feedString("aud:\(digest)", into: &hasher) }
            hasher.update(data: Data([0x1E]))
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    public static func hashFromRawOpenAIMessages(
        _ rawMessages: [[String: Any]],
        modelId: String,
        adapterSHA: String? = nil
    ) -> String {
        let normalized = rawMessages.map { raw -> CanonicalCacheMessage in
            let role = (raw["role"] as? String) ?? "user"
            let text = normalizeContent(rawJSON: raw["content"])
            let toolCallId = raw["tool_call_id"] as? String
            return CanonicalCacheMessage(role: role, text: text, toolCallId: toolCallId)
        }
        return hash(messages: normalized, modelId: modelId, adapterSHA: adapterSHA)
    }

    private static func feedString(_ value: String, into hasher: inout SHA256) {
        let bytes = Array(value.utf8)
        var length = UInt64(bytes.count).littleEndian
        withUnsafeBytes(of: &length) { hasher.update(bufferPointer: $0) }
        hasher.update(data: bytes)
    }
}

public enum PromptCacheStorePolicy: Sendable, Equatable {
    case store
    case noStore

    public static func resolve(xCacheStoreHeader: String?, cacheControlHeader: String?) -> PromptCacheStorePolicy {
        if let value = xCacheStoreHeader?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           value == "off" || value == "false" || value == "0" || value == "no" {
            return .noStore
        }
        if let cc = cacheControlHeader?.lowercased() {
            let tokens = cc.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            if tokens.contains("no-store") {
                return .noStore
            }
        }
        return .store
    }

    public var allowsRAMStore: Bool { self == .store }
    public var allowsSSDStore: Bool { self == .store }
    public var allowsBoundaryStore: Bool { self == .store }
}
