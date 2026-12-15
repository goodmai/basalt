import Foundation

public enum StreamValidationError: Error, Sendable, Equatable, LocalizedError {
    case missingFile(path: String)
    case substringNotFound(path: String, field: String)
    case invalidField(field: String, reason: String)

    public var errorDescription: String? {
        switch self {
        case .missingFile(let path):
            "file does not exist: \(path)"
        case .substringNotFound(let path, let field):
            "field '\(field)' did not match target file \(path)"
        case .invalidField(let field, let reason):
            "invalid field '\(field)': \(reason)"
        }
    }
}

public struct StreamingToolFieldParser: Sendable {
    public enum FieldValue: Sendable, Equatable {
        case string(String)
        case number(String)
        case bool(Bool)
        case null
        case rawJSON(String)

        public var stringValue: String? {
            if case .string(let value) = self { return value }
            return nil
        }
    }

    public enum Event: Sendable, Equatable {
        case partialField(name: String, value: String)
        case completedField(name: String, value: FieldValue)
        case completedObject
        case failed(String)
    }

    private enum State: Sendable {
        case expectOpen
        case expectKeyOrClose
        case readingKey
        case expectColon
        case expectValue
        case readingString
        case readingPrimitive
        case readingNested(depth: Int, inString: Bool, escaped: Bool)
        case expectCommaOrClose
        case finished
        case failed
    }

    private struct StringDecoder: Sendable {
        var buffer = ""
        var escaped = false
        var unicodeDigits: String?
        var pendingHighSurrogate: UInt32?

        mutating func reset() {
            buffer.removeAll(keepingCapacity: true)
            escaped = false
            unicodeDigits = nil
            pendingHighSurrogate = nil
        }

        mutating func feed(_ ch: Character) -> (done: Bool, error: String?) {
            if var hex = unicodeDigits {
                guard ch.isASCII && ch.isHexDigit else {
                    unicodeDigits = nil
                    return (false, "invalid unicode escape")
                }
                hex.append(ch)
                if hex.count < 4 {
                    unicodeDigits = hex
                    return (false, nil)
                }
                unicodeDigits = nil
                return appendUnicodeHex(hex)
            }
            if escaped {
                escaped = false
                return appendEscaped(ch)
            }
            if ch == "\\" { escaped = true; return (false, nil) }
            if ch == "\"" {
                if pendingHighSurrogate != nil { return (false, "unpaired high surrogate") }
                return (true, nil)
            }
            buffer.append(ch)
            return (false, nil)
        }

        private mutating func appendEscaped(_ ch: Character) -> (done: Bool, error: String?) {
            switch ch {
            case "\"", "\\", "/": buffer.append(ch)
            case "b": buffer.append("\u{08}")
            case "f": buffer.append("\u{0C}")
            case "n": buffer.append("\n")
            case "r": buffer.append("\r")
            case "t": buffer.append("\t")
            case "u": unicodeDigits = ""
            default: return (false, "invalid JSON escape \\\(ch)")
            }
            return (false, nil)
        }

        private mutating func appendUnicodeHex(_ hex: String) -> (done: Bool, error: String?) {
            guard let code = UInt32(hex, radix: 16) else { return (false, "invalid unicode hex") }
            if (0xD800 ... 0xDBFF).contains(code) {
                if pendingHighSurrogate != nil { return (false, "consecutive high surrogate") }
                pendingHighSurrogate = code
                return (false, nil)
            }
            if (0xDC00 ... 0xDFFF).contains(code) {
                guard let high = pendingHighSurrogate else { return (false, "unpaired low surrogate") }
                pendingHighSurrogate = nil
                let scalarVal = 0x10000 + ((high - 0xD800) << 10) + (code - 0xDC00)
                guard let scalar = UnicodeScalar(scalarVal) else { return (false, "invalid surrogate pair") }
                buffer.unicodeScalars.append(scalar)
                return (false, nil)
            }
            if pendingHighSurrogate != nil { return (false, "unpaired high surrogate") }
            guard let scalar = UnicodeScalar(code) else { return (false, "invalid unicode scalar") }
            buffer.unicodeScalars.append(scalar)
            return (false, nil)
        }
    }

    private var state: State = .expectOpen
    private var decoder = StringDecoder()
    private var currentKey = ""
    private var valueBuffer = ""
    public private(set) var partialFields: [String: String] = [:]
    public private(set) var completedFields: [String: FieldValue] = [:]
    public var isComplete: Bool { if case .finished = state { true } else { false } }
    public var isFailed: Bool { if case .failed = state { true } else { false } }

    public init() {}

    public mutating func feed(_ chunk: String) -> [Event] {
        var events: [Event] = []
        var emittedPartialThisChunk = false
        for ch in chunk {
            if stateIsTerminal { break }
            let countBefore = events.count
            step(ch, into: &events)
            if events.count > countBefore { emittedPartialThisChunk = false }
            if case .readingString = state, !currentKey.isEmpty {
                partialFields[currentKey] = decoder.buffer
                emittedPartialThisChunk = true
            }
        }
        if emittedPartialThisChunk, case .readingString = state, !currentKey.isEmpty {
            events.append(.partialField(name: currentKey, value: decoder.buffer))
        }
        return events
    }

    public static func extractPartialValues(from partialJSON: String) -> [String: String] {
        var parser = StreamingToolFieldParser()
        _ = parser.feed(partialJSON)
        var values = parser.partialFields
        for (key, field) in parser.completedFields {
            switch field {
            case .string(let s): values[key] = s
            case .number(let n): values[key] = n
            case .bool(let b): values[key] = b ? "true" : "false"
            case .null: values[key] = "null"
            case .rawJSON(let raw): values[key] = raw
            }
        }
        return values
    }
}

extension StreamingToolFieldParser {
    private var stateIsTerminal: Bool {
        switch state {
        case .finished, .failed: true
        default: false
        }
    }

    private mutating func fail(_ reason: String, into events: inout [Event]) {
        state = .failed
        events.append(.failed(reason))
    }

    private mutating func step(_ ch: Character, into events: inout [Event]) {
        switch state {
        case .expectOpen, .expectKeyOrClose, .expectColon, .expectValue, .expectCommaOrClose:
            stepStructural(ch, into: &events)
        case .readingKey, .readingString, .readingPrimitive:
            stepLeafValue(ch, into: &events)
        case .readingNested(let depth, let inString, let escaped):
            stepNested(ch, depth: depth, inString: inString, escaped: escaped, into: &events)
        case .finished, .failed:
            break
        }
    }

    private mutating func stepStructural(_ ch: Character, into events: inout [Event]) {
        switch state {
        case .expectOpen:
            if !ch.isWhitespace {
                if ch == "{" { state = .expectKeyOrClose } else { fail("expected '{'", into: &events) }
            }
        case .expectColon:
            if !ch.isWhitespace {
                if ch == ":" { state = .expectValue } else { fail("expected ':'", into: &events) }
            }
        case .expectValue:
            stepExpectValue(ch, into: &events)
        case .expectKeyOrClose, .expectCommaOrClose:
            stepSeparator(ch, into: &events)
        default:
            break
        }
    }

    private mutating func stepSeparator(_ ch: Character, into events: inout [Event]) {
        guard !ch.isWhitespace else { return }
        if ch == "}" {
            state = .finished
            events.append(.completedObject)
            return
        }
        if case .expectKeyOrClose = state {
            if ch == "\"" { decoder.reset(); state = .readingKey }
            else { fail("expected key or '}'", into: &events) }
        } else {
            if ch == "," { state = .expectKeyOrClose }
            else { fail("expected ',' or '}'", into: &events) }
        }
    }

    private mutating func stepLeafValue(_ ch: Character, into events: inout [Event]) {
        switch state {
        case .readingKey:
            let res = decoder.feed(ch)
            if let err = res.error { fail(err, into: &events); return }
            if res.done { currentKey = decoder.buffer; state = .expectColon }
        case .readingString:
            let res = decoder.feed(ch)
            if let err = res.error { fail(err, into: &events); return }
            if res.done {
                let val = FieldValue.string(decoder.buffer)
                partialFields[currentKey] = decoder.buffer
                completedFields[currentKey] = val
                events.append(.completedField(name: currentKey, value: val))
                state = .expectCommaOrClose
            }
        case .readingPrimitive:
            stepPrimitive(ch, into: &events)
        default:
            break
        }
    }

    private mutating func stepExpectValue(_ ch: Character, into events: inout [Event]) {
        if ch.isWhitespace { return }
        if ch == "\"" {
            decoder.reset()
            state = .readingString
        } else if ch == "{" || ch == "[" {
            valueBuffer = String(ch)
            state = .readingNested(depth: 1, inString: false, escaped: false)
        } else if ch == "-" || ch.isNumber || ch == "t" || ch == "f" || ch == "n" {
            valueBuffer = String(ch)
            state = .readingPrimitive
        } else {
            fail("unexpected value token '\(ch)'", into: &events)
        }
    }

    private mutating func stepPrimitive(_ ch: Character, into events: inout [Event]) {
        if ch == "," || ch == "}" || ch.isWhitespace {
            guard let value = parsePrimitive(valueBuffer) else {
                fail("invalid primitive '\(valueBuffer)'", into: &events)
                return
            }
            completedFields[currentKey] = value
            events.append(.completedField(name: currentKey, value: value))
            valueBuffer.removeAll(keepingCapacity: true)
            if ch == "," { state = .expectKeyOrClose }
            else if ch == "}" { state = .finished; events.append(.completedObject) }
            else { state = .expectCommaOrClose }
        } else {
            valueBuffer.append(ch)
        }
    }

    private mutating func stepNested(
        _ ch: Character,
        depth: Int,
        inString: Bool,
        escaped: Bool,
        into events: inout [Event]
    ) {
        valueBuffer.append(ch)
        if inString {
            if escaped { state = .readingNested(depth: depth, inString: true, escaped: false) }
            else if ch == "\\" { state = .readingNested(depth: depth, inString: true, escaped: true) }
            else if ch == "\"" { state = .readingNested(depth: depth, inString: false, escaped: false) }
            return
        }
        if ch == "\"" { state = .readingNested(depth: depth, inString: true, escaped: false); return }
        var nextDepth = depth
        if ch == "{" || ch == "[" { nextDepth += 1 }
        else if ch == "}" || ch == "]" { nextDepth -= 1 }
        if nextDepth == 0 {
            let val = FieldValue.rawJSON(valueBuffer)
            completedFields[currentKey] = val
            events.append(.completedField(name: currentKey, value: val))
            valueBuffer.removeAll(keepingCapacity: true)
            state = .expectCommaOrClose
        } else {
            state = .readingNested(depth: nextDepth, inString: false, escaped: false)
        }
    }

    private func parsePrimitive(_ raw: String) -> FieldValue? {
        switch raw {
        case "true": return .bool(true)
        case "false": return .bool(false)
        case "null": return .null
        default:
            return Double(raw) != nil ? .number(raw) : nil
        }
    }
}

public struct StreamingToolEditValidator: Sendable {
    public let requiresExistingFile: Bool
    private let readFile: @Sendable (String) -> String?
    public private(set) var resolvedPath: String?
    public private(set) var baseContent: String?
    private var pendingOld: (field: String, value: String)?

    public init(
        requiresExistingFile: Bool = true,
        readFile: @escaping @Sendable (String) -> String? = Self.diskReader
    ) {
        self.requiresExistingFile = requiresExistingFile
        self.readFile = readFile
    }

    public mutating func observe(
        field name: String,
        value: StreamingToolFieldParser.FieldValue
    ) throws(StreamValidationError) -> String? {
        if name == "path" || name == "file_path" {
            guard let path = value.stringValue, !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidField(field: name, reason: "path must be a non-empty string")
            }
            resolvedPath = path
            let content = readFile(path)
            if requiresExistingFile && content == nil {
                throw .missingFile(path: path)
            }
            baseContent = content
            if let pending = pendingOld, let content, !content.contains(pending.value) {
                throw .substringNotFound(path: path, field: pending.field)
            }
            pendingOld = nil
            return content
        }
        if name == "old" || name == "old_string" || name == "oldText" {
            guard let oldValue = value.stringValue else {
                throw .invalidField(field: name, reason: "expected string")
            }
            if let content = baseContent {
                if !content.contains(oldValue) {
                    throw .substringNotFound(path: resolvedPath ?? "", field: name)
                }
            } else {
                pendingOld = (name, oldValue)
            }
        }
        return nil
    }

    public static let diskReader: @Sendable (String) -> String? = { path in
        guard let data = try? PosixIO.readRegularFile(path: path, maxBytes: 16 * 1024 * 1024) else { return nil }
        return String(data: data, encoding: .utf8)
    }
}
