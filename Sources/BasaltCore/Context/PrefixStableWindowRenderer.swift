import Foundation

public struct WindowMessageEntry: Sendable, Equatable, Codable {
    public let message: ChatMessageInput
    public let timestamp: Date

    public init(message: ChatMessageInput, timestamp: Date) {
        self.message = message
        self.timestamp = timestamp
    }

    public init(
        role: ChatMessageInput.Role,
        text: String,
        timestamp: Date,
        toolCalls: [ToolCallOutput]? = nil,
        toolCallId: String? = nil,
        toolName: String? = nil
    ) {
        self.message = ChatMessageInput(
            role: role,
            text: text,
            toolCalls: toolCalls,
            toolCallId: toolCallId,
            toolName: toolName
        )
        self.timestamp = timestamp
    }
}

public struct TimeBoundaryEmitter: Sendable, Equatable {
    public let timeZone: TimeZone
    public private(set) var lastDayKey: Int?
    public private(set) var lastMinuteBucket: Int64?

    public init(timeZone: TimeZone = TimeZone(secondsFromGMT: 0)!) {
        self.timeZone = timeZone
    }

    public mutating func emitMarker(for timestamp: Date) -> String? {
        let bucket = PrefixStableWindowRenderer.minuteBucket(for: timestamp)
        if lastMinuteBucket == bucket {
            return nil
        }
        lastMinuteBucket = bucket
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = timeZone
        let aligned = Date(timeIntervalSince1970: TimeInterval(bucket * 60))
        let parts = calendar.dateComponents([.year, .month, .day, .hour, .minute], from: aligned)
        let year = parts.year ?? 1970
        let month = parts.month ?? 1
        let day = parts.day ?? 1
        let hour = parts.hour ?? 0
        let minute = parts.minute ?? 0
        let dayKey = year * 10_000 + month * 100 + day
        if lastDayKey != dayKey {
            lastDayKey = dayKey
            return "--- \(pad4(year))-\(pad2(month))-\(pad2(day)) \(pad2(hour)):\(pad2(minute)):00 ---"
        }
        return "--- \(pad2(hour)):\(pad2(minute)):00 ---"
    }

    private func pad2(_ value: Int) -> String {
        value < 10 && value >= 0 ? "0\(value)" : "\(value)"
    }

    private func pad4(_ value: Int) -> String {
        if value >= 1000 || value < 0 { return "\(value)" }
        if value >= 100 { return "0\(value)" }
        if value >= 10 { return "00\(value)" }
        return "000\(value)"
    }
}

public enum PrefixStableWindowRenderer {
    public static func minuteBucket(for timestamp: Date) -> Int64 {
        Int64(floor(timestamp.timeIntervalSince1970 / 60.0))
    }

    public static func alignToMinute(_ timestamp: Date) -> Date {
        Date(timeIntervalSince1970: TimeInterval(minuteBucket(for: timestamp) * 60))
    }

    public static func render(
        _ entries: [WindowMessageEntry],
        timeZone: TimeZone = TimeZone(secondsFromGMT: 0)!
    ) -> [ChatMessageInput] {
        var emitter = TimeBoundaryEmitter(timeZone: timeZone)
        var rawMessages: [ChatMessageInput] = []
        rawMessages.reserveCapacity(entries.count)
        for entry in entries {
            let input = entry.message
            let renderedText: String
            if input.role == .user, let marker = emitter.emitMarker(for: entry.timestamp) {
                renderedText = input.text.isEmpty ? marker : "\(marker)\n\(input.text)"
            } else {
                renderedText = input.text
            }
            let rendered = ChatMessageInput(
                role: input.role,
                text: renderedText,
                toolCalls: input.toolCalls,
                toolCallId: input.toolCallId,
                toolName: input.toolName,
                images: input.images
            ).withAudios(input.audios)
            rawMessages.append(rendered)
        }
        return coalesceAdjacentUserMessages(rawMessages)
    }

    public static func coalesceAdjacentUserMessages(_ messages: [ChatMessageInput]) -> [ChatMessageInput] {
        var result: [ChatMessageInput] = []
        result.reserveCapacity(messages.count)
        for message in messages {
            if message.role == .user, let previous = result.last, previous.role == .user {
                let mergedText = [previous.text, message.text]
                    .filter { !$0.isEmpty }
                    .joined(separator: "\n\n")
                let merged = ChatMessageInput(
                    role: .user,
                    text: mergedText,
                    images: previous.images + message.images
                ).withAudios(previous.audios + message.audios)
                result[result.count - 1] = merged
            } else {
                result.append(message)
            }
        }
        return result
    }

    public static func sharedPrefixMessageCount(
        previous: [ChatMessageInput],
        current: [ChatMessageInput]
    ) -> Int {
        var count = 0
        for (lhs, rhs) in zip(previous, current) {
            guard lhs == rhs else { break }
            count += 1
        }
        return count
    }

    public static func prefixCacheHash(
        _ entries: [WindowMessageEntry],
        modelId: String,
        adapterSHA: String? = nil,
        timeZone: TimeZone = TimeZone(secondsFromGMT: 0)!
    ) -> String {
        let rendered = render(entries, timeZone: timeZone)
        let canonical = rendered.map(CanonicalCacheMessage.init)
        return CanonicalPromptCacheHash.hash(messages: canonical, modelId: modelId, adapterSHA: adapterSHA)
    }
}
