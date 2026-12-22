import Foundation

public struct SSEEvent: Sendable, Equatable {
    public var name: String?
    public var data: String

    public init(name: String? = nil, data: String) {
        (self.name, self.data) = (name, data)
    }
}

public enum SSEParserError: Error, Sendable, Equatable {
    case lineTooLong
    case eventTooLarge
    case tooManyDataLines
}

public struct SSEParser: Sendable {
    public static let defaultMaxLineBytes = 16 * 1024 * 1024
    public static let defaultMaxEventBytes = 16 * 1024 * 1024
    public static let defaultMaxDataLines = 4096

    public let maxLineBytes: Int
    public let maxEventBytes: Int
    public let maxDataLines: Int

    private var line: [UInt8] = []
    private var name: String?
    private var nameBytes = 0
    private var data: [String] = []
    private var eventBytes = 0
    private var discardingLine = false
    private var discardingEvent = false

    public init(
        maxLineBytes: Int = SSEParser.defaultMaxLineBytes,
        maxEventBytes: Int = SSEParser.defaultMaxEventBytes,
        maxDataLines: Int = SSEParser.defaultMaxDataLines
    ) {
        self.maxLineBytes = max(1, maxLineBytes)
        self.maxEventBytes = max(1, maxEventBytes)
        self.maxDataLines = max(1, maxDataLines)
    }

    public mutating func feed(_ bytes: some Sequence<UInt8>) -> [SSEEvent] {
        var events: [SSEEvent] = []
        for byte in bytes {
            if let event = consumeByte(byte) { events.append(event) }
        }
        return events
    }

    public mutating func feedBounded(_ bytes: some Sequence<UInt8>) throws(SSEParserError) -> [SSEEvent] {
        var events: [SSEEvent] = []
        for byte in bytes {
            guard byte == UInt8(ascii: "\n") else {
                guard line.count < maxLineBytes else {
                    resetAll()
                    throw .lineTooLong
                }
                line.append(byte)
                continue
            }
            if line.last == UInt8(ascii: "\r") { line.removeLast() }
            let text = String(decoding: line, as: UTF8.self)
            line.removeAll(keepingCapacity: true)
            if let event = try finishBounded(text) { events.append(event) }
        }
        return events
    }

    private mutating func consumeByte(_ byte: UInt8) -> SSEEvent? {
        if byte == UInt8(ascii: "\n") {
            return consumeNewline()
        }
        if discardingLine { return nil }
        if discardingEvent {
            if byte == UInt8(ascii: "\r") && line.isEmpty {
                line.append(byte)
            } else {
                discardingLine = true
                line.removeAll(keepingCapacity: true)
            }
            return nil
        }
        guard line.count < maxLineBytes else {
            line.removeAll(keepingCapacity: true)
            resetEvent()
            discardingLine = true
            discardingEvent = true
            return nil
        }
        line.append(byte)
        return nil
    }

    private mutating func consumeNewline() -> SSEEvent? {
        if line.last == UInt8(ascii: "\r") { line.removeLast() }
        let wasDiscardingLine = discardingLine
        discardingLine = false
        let isEmpty = !wasDiscardingLine && line.isEmpty
        if discardingEvent {
            line.removeAll(keepingCapacity: true)
            if isEmpty { discardingEvent = false }
            return nil
        }
        if wasDiscardingLine {
            line.removeAll(keepingCapacity: true)
            resetEvent()
            discardingEvent = true
            return nil
        }
        let text = String(decoding: line, as: UTF8.self)
        line.removeAll(keepingCapacity: true)
        do {
            return try finishBounded(text)
        } catch {
            discardingEvent = true
            return nil
        }
    }

    private mutating func finishBounded(_ text: String) throws(SSEParserError) -> SSEEvent? {
        guard !text.isEmpty else {
            defer { resetEvent() }
            return data.isEmpty ? nil : SSEEvent(name: name, data: data.joined(separator: "\n"))
        }
        guard !text.hasPrefix(":") else { return nil }
        let field = text.prefix { $0 != ":" }
        var value = text.dropFirst(field.count + 1)
        if value.first == " " { value = value.dropFirst() }
        switch field {
        case "data":
            guard data.count < maxDataLines else {
                resetEvent()
                throw .tooManyDataLines
            }
            let added = value.utf8.count + (data.isEmpty ? 0 : 1)
            guard added <= maxEventBytes, eventBytes <= maxEventBytes - added else {
                resetEvent()
                throw .eventTooLarge
            }
            data.append(String(value))
            eventBytes += added
        case "event":
            let nextBytes = value.utf8.count
            let withoutName = eventBytes - nameBytes
            guard nextBytes <= maxEventBytes, withoutName <= maxEventBytes - nextBytes else {
                resetEvent()
                throw .eventTooLarge
            }
            name = String(value)
            nameBytes = nextBytes
            eventBytes = withoutName + nextBytes
        default: break
        }
        return nil
    }

    private mutating func resetEvent() {
        name = nil
        nameBytes = 0
        data = []
        eventBytes = 0
    }

    private mutating func resetAll() {
        line.removeAll(keepingCapacity: false)
        resetEvent()
        discardingLine = false
        discardingEvent = false
    }
}
