import Foundation

public enum ElidedJSONSpecError: Error, Sendable, Equatable, LocalizedError {
    case inputTooLarge(byteCount: Int, limit: Int)
    case invalidMaxDepth(Int)
    case invalidMaxASTNodes(Int)
    case nestingDepthExceeded(depth: Int, limit: Int)
    case unbalancedDelimiters
    case unclosedString
    case containsNullByte
    case invalidUTF8
    case malformedJSON
    case duplicateKey(String)
    case astNodeLimitExceeded(limit: Int)
    case refCycleDetected(String)
    case unresolvedRef(String)
    case invalidRef(String)
    case invalidEOSTokenID(Int)

    public var errorDescription: String? {
        switch self {
        case .inputTooLarge(let count, let limit): "JSON input (\(count) bytes) exceeds limit (\(limit) bytes)"
        case .invalidMaxDepth(let depth): "maxDepth \(depth) must be in 1...128"
        case .invalidMaxASTNodes(let nodes): "maxASTNodes \(nodes) must be in 1...4096"
        case .nestingDepthExceeded(let depth, let limit): "JSON nesting depth \(depth) exceeds limit \(limit)"
        case .unbalancedDelimiters: "JSON contains unbalanced object or array delimiters"
        case .unclosedString: "JSON contains an unclosed string literal"
        case .containsNullByte: "JSON input must not contain NUL bytes"
        case .invalidUTF8: "JSON input is not valid UTF-8"
        case .malformedJSON: "JSON input is syntactically invalid"
        case .duplicateKey(let key): "JSON object contains duplicate key '\(key)'"
        case .astNodeLimitExceeded(let limit): "JSON AST exceeds node cap \(limit)"
        case .refCycleDetected(let ref): "JSON schema $ref cycle detected at '\(ref)'"
        case .unresolvedRef(let ref): "JSON schema $ref '\(ref)' does not resolve"
        case .invalidRef(let ref): "JSON schema $ref '\(ref)' must be a local JSON Pointer"
        case .invalidEOSTokenID(let token): "EOS token ID \(token) must be non-negative"
        }
    }
}

public struct ElidedJSONSpecOptions: Sendable, Equatable {
    public static let defaultMaxDepth = 64
    public static let hardCapMaxDepth = 128
    public static let defaultMaxASTNodes = 4096
    public static let defaultMaxInputBytes = 1024 * 1024

    public let maxDepth: Int
    public let maxASTNodes: Int
    public let maxInputBytes: Int
    public let eosTokenIDs: [Int]

    public init(
        maxDepth: Int = defaultMaxDepth,
        maxASTNodes: Int = defaultMaxASTNodes,
        maxInputBytes: Int = defaultMaxInputBytes,
        eosTokenIDs: [Int] = []
    ) {
        self.maxDepth = maxDepth
        self.maxASTNodes = maxASTNodes
        self.maxInputBytes = maxInputBytes
        self.eosTokenIDs = eosTokenIDs
    }
}

public struct ElidedJSONSpec: Sendable, Equatable {
    public let root: OrderedJSON
    public let canonicalJSON: String
    public let maxObservedDepth: Int
    public let astNodeCount: Int
    public let resolvedRefs: [String]
    public let eosTokenIDs: [Int]

    public init(
        root: OrderedJSON,
        canonicalJSON: String,
        maxObservedDepth: Int,
        astNodeCount: Int,
        resolvedRefs: [String],
        eosTokenIDs: [Int]
    ) {
        self.root = root
        self.canonicalJSON = canonicalJSON
        self.maxObservedDepth = maxObservedDepth
        self.astNodeCount = astNodeCount
        self.resolvedRefs = resolvedRefs
        self.eosTokenIDs = eosTokenIDs
    }
}

public enum ElidedJSONSpecCore: Sendable {
    public static func resolveEOSTokenIDs(_ rawIDs: [Int]) throws(ElidedJSONSpecError) -> [Int] {
        var seen = Set<Int>()
        var out: [Int] = []
        out.reserveCapacity(rawIDs.count)
        for tokenID in rawIDs {
            guard tokenID >= 0 else { throw .invalidEOSTokenID(tokenID) }
            if seen.insert(tokenID).inserted {
                out.append(tokenID)
            }
        }
        return out
    }

    public static func preScan(
        bytes: Span<UInt8>,
        maxDepth: Int = ElidedJSONSpecOptions.defaultMaxDepth,
        maxInputBytes: Int = ElidedJSONSpecOptions.defaultMaxInputBytes,
        maxASTNodes: Int = ElidedJSONSpecOptions.defaultMaxASTNodes
    ) throws(ElidedJSONSpecError) -> Int {
        try validatePreScanInput(bytes: bytes, maxDepth: maxDepth, maxInputBytes: maxInputBytes, maxASTNodes: maxASTNodes)
        return try scanStructure(bytes: bytes, maxDepth: maxDepth, maxASTNodes: maxASTNodes)
    }

    private static func validatePreScanInput(
        bytes: Span<UInt8>,
        maxDepth: Int,
        maxInputBytes: Int,
        maxASTNodes: Int
    ) throws(ElidedJSONSpecError) {
        guard maxDepth >= 1, maxDepth <= ElidedJSONSpecOptions.hardCapMaxDepth else {
            throw .invalidMaxDepth(maxDepth)
        }
        guard maxInputBytes >= 1, maxInputBytes <= ElidedJSONSpecOptions.defaultMaxInputBytes else {
            throw .inputTooLarge(byteCount: bytes.count, limit: ElidedJSONSpecOptions.defaultMaxInputBytes)
        }
        guard maxASTNodes >= 1, maxASTNodes <= ElidedJSONSpecOptions.defaultMaxASTNodes else {
            throw .invalidMaxASTNodes(maxASTNodes)
        }
        guard bytes.count <= maxInputBytes else {
            throw .inputTooLarge(byteCount: bytes.count, limit: maxInputBytes)
        }
        guard !JSONNesting.containsZero(bytes) else { throw .containsNullByte }
        guard (try? UTF8Span(validating: bytes)) != nil else { throw .invalidUTF8 }
    }

    private static func scanStructure(
        bytes: Span<UInt8>,
        maxDepth: Int,
        maxASTNodes: Int
    ) throws(ElidedJSONSpecError) -> Int {
        var expectedClosers: [UInt8] = []
        expectedClosers.reserveCapacity(min(maxDepth, 64))
        var deepest = 0
        var nodeEstimate = 1
        var index = 0
        while index < bytes.count {
            let byte = bytes[index]
            switch byte {
            case UInt8(ascii: "\""):
                let close = JSONNesting.closingQuote(in: bytes, after: index)
                guard close < bytes.count else { throw .unclosedString }
                if containsEscapedNull(bytes, start: index + 1, end: close) { throw .containsNullByte }
                index = close
            case UInt8(ascii: "{"), UInt8(ascii: "["):
                expectedClosers.append(byte == UInt8(ascii: "{") ? UInt8(ascii: "}") : UInt8(ascii: "]"))
                deepest = max(deepest, expectedClosers.count)
                nodeEstimate += 1
                if expectedClosers.count > maxDepth { throw .nestingDepthExceeded(depth: expectedClosers.count, limit: maxDepth) }
                if nodeEstimate > maxASTNodes { throw .astNodeLimitExceeded(limit: maxASTNodes) }
            case UInt8(ascii: ","):
                nodeEstimate += 1
                if nodeEstimate > maxASTNodes { throw .astNodeLimitExceeded(limit: maxASTNodes) }
            case UInt8(ascii: "}"), UInt8(ascii: "]"):
                guard let expected = expectedClosers.popLast(), expected == byte else { throw .unbalancedDelimiters }
            default:
                break
            }
            index += 1
        }
        guard expectedClosers.isEmpty else { throw .unbalancedDelimiters }
        return deepest
    }

    private static func containsEscapedNull(_ bytes: Span<UInt8>, start: Int, end: Int) -> Bool {
        var idx = start
        while idx < end {
            if bytes[idx] == UInt8(ascii: "\\") {
                if idx + 5 < end,
                   bytes[idx + 1] == UInt8(ascii: "u"),
                   bytes[idx + 2] == UInt8(ascii: "0"),
                   bytes[idx + 3] == UInt8(ascii: "0"),
                   bytes[idx + 4] == UInt8(ascii: "0"),
                   bytes[idx + 5] == UInt8(ascii: "0") {
                    return true
                }
                idx += 2
                continue
            }
            idx += 1
        }
        return false
    }

    public static func parse(
        _ json: String,
        options: ElidedJSONSpecOptions = ElidedJSONSpecOptions()
    ) throws(ElidedJSONSpecError) -> ElidedJSONSpec {
        let utf8 = json.utf8Span
        return try parse(utf8.span, options: options)
    }

    public static func parse(
        _ data: Data,
        options: ElidedJSONSpecOptions = ElidedJSONSpecOptions()
    ) throws(ElidedJSONSpecError) -> ElidedJSONSpec {
        try parse(data.span, options: options)
    }

    public static func parse(
        _ bytes: Span<UInt8>,
        options: ElidedJSONSpecOptions = ElidedJSONSpecOptions()
    ) throws(ElidedJSONSpecError) -> ElidedJSONSpec {
        guard options.maxASTNodes >= 1, options.maxASTNodes <= ElidedJSONSpecOptions.defaultMaxASTNodes else {
            throw .invalidMaxASTNodes(options.maxASTNodes)
        }
        let eosIDs = try resolveEOSTokenIDs(options.eosTokenIDs)
        let observedDepth = try preScan(
            bytes: bytes,
            maxDepth: options.maxDepth,
            maxInputBytes: options.maxInputBytes,
            maxASTNodes: options.maxASTNodes
        )
        let hasBOM = bytes.count >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF
        let body = hasBOM ? bytes.extracting(droppingFirst: 3) : bytes
        var cursor = OrderedJSON.Cursor()
        cursor.rejectDuplicateKeys = false
        let root: OrderedJSON
        do {
            root = try OrderedJSON.readValue(in: body, cursor: &cursor)
        } catch {
            throw .malformedJSON
        }
        OrderedJSON.skipWhitespace(in: body, at: &cursor.index)
        guard cursor.index == body.count else { throw .malformedJSON }

        var validator = ASTValidator(
            root: root,
            maxDepth: options.maxDepth,
            maxNodes: options.maxASTNodes
        )
        _ = try validator.validate(root, depth: 0, position: .schema)
        var canonical = ""
        canonical.reserveCapacity(bytes.count)
        writeCanonical(root, into: &canonical)
        return ElidedJSONSpec(
            root: root,
            canonicalJSON: canonical,
            maxObservedDepth: observedDepth,
            astNodeCount: validator.nodeCount,
            resolvedRefs: validator.resolvedRefs,
            eosTokenIDs: eosIDs
        )
    }
}

extension ElidedJSONSpecCore {
    private static func writeCanonical(_ node: OrderedJSON, into out: inout String) {
        switch node {
        case .scalar(let raw):
            out.append(raw)
        case .array(let items):
            out.append("[")
            for idx in items.indices {
                if idx > 0 { out.append(",") }
                writeCanonical(items[idx], into: &out)
            }
            out.append("]")
        case .object(let members):
            out.append("{")
            for idx in members.indices {
                if idx > 0 { out.append(",") }
                out.append(members[idx].quotedKey)
                out.append(":")
                writeCanonical(members[idx].value, into: &out)
            }
            out.append("}")
        }
    }

    public static func encodeStringScalar(_ value: String) -> String {
        var out = "\""
        out.reserveCapacity(value.utf8.count + 2)
        for scalar in value.unicodeScalars {
            switch scalar.value {
            case 0x22: out.append("\\\"")
            case 0x5C: out.append("\\\\")
            case 0x08: out.append("\\b")
            case 0x0C: out.append("\\f")
            case 0x0A: out.append("\\n")
            case 0x0D: out.append("\\r")
            case 0x09: out.append("\\t")
            case 0x00 ..< 0x20:
                let hex = String(scalar.value, radix: 16, uppercase: false)
                out.append("\\u" + String(repeating: "0", count: max(0, 4 - hex.count)) + hex)
            default:
                out.unicodeScalars.append(scalar)
            }
        }
        out.append("\"")
        return out
    }

    public static func encodeBoolScalar(_ value: Bool) -> String {
        value ? "true" : "false"
    }

    public static func encodeNullScalar() -> String {
        "null"
    }
}

private struct ASTValidator {
    enum SchemaPosition {
        case schema
        case schemaMap
        case literal
    }
    private static let schemaMapKeys: Set<String> = [
        "properties", "$defs", "definitions", "patternProperties", "dependentSchemas",
    ]
    private static let literalKeys: Set<String> = [
        "default", "examples", "const", "enum",
    ]
    let root: OrderedJSON
    let maxDepth: Int
    let maxNodes: Int
    var nodeCount = 0
    var activeRefs = Set<String>()
    var seenResolvedRefs = Set<String>()
    var resolvedRefs: [String] = []
    var resolvedTargetCache: [String: OrderedJSON] = [:]
    var validatedSubtreeDepth: [String: Int] = [:]

    mutating func validate(_ node: OrderedJSON, depth: Int, position: SchemaPosition) throws(ElidedJSONSpecError) -> Int {
        if depth > maxDepth {
            throw .nestingDepthExceeded(depth: depth, limit: maxDepth)
        }
        nodeCount += 1
        guard nodeCount <= maxNodes else {
            throw .astNodeLimitExceeded(limit: maxNodes)
        }
        switch node {
        case .scalar:
            return 0
        case .array(let items):
            var maxChildDepth = 0
            for item in items {
                maxChildDepth = max(maxChildDepth, 1 + (try validate(item, depth: depth + 1, position: position)))
            }
            return maxChildDepth
        case .object(let members):
            var seenKeys = Set<String>()
            var refValue: OrderedJSON?
            for member in members {
                guard seenKeys.insert(member.key).inserted else {
                    throw .duplicateKey(member.key)
                }
                if position == .schema && member.key == "$ref" {
                    refValue = member.value
                }
            }
            var maxChildDepth = 0
            if let refValue {
                maxChildDepth = max(maxChildDepth, 1 + (try validateRef(refValue, depth: depth + 1)))
            }
            for member in members {
                let childPosition = nextPosition(current: position, key: member.key)
                maxChildDepth = max(maxChildDepth, 1 + (try validate(member.value, depth: depth + 1, position: childPosition)))
            }
            return maxChildDepth
        }
    }

    private func nextPosition(current: SchemaPosition, key: String) -> SchemaPosition {
        switch current {
        case .schema:
            if Self.schemaMapKeys.contains(key) { return .schemaMap }
            if Self.literalKeys.contains(key) { return .literal }
            return .schema
        case .schemaMap:
            return .schema
        case .literal:
            return .literal
        }
    }

    mutating func validateRef(_ value: OrderedJSON, depth: Int) throws(ElidedJSONSpecError) -> Int {
        guard case .scalar(let quoted) = value, quoted.hasPrefix("\"") else {
            throw .invalidRef(value.text)
        }
        let pointer = OrderedJSON.Reader.decoded(quoted)
        guard pointer == "#" || pointer.hasPrefix("#/") else {
            throw .invalidRef(pointer)
        }
        if let cachedDepth = validatedSubtreeDepth[pointer] {
            if depth + cachedDepth > maxDepth {
                throw .nestingDepthExceeded(depth: depth + cachedDepth, limit: maxDepth)
            }
            return cachedDepth
        }
        guard activeRefs.insert(pointer).inserted else {
            throw .refCycleDetected(pointer)
        }
        defer { activeRefs.remove(pointer) }
        let target: OrderedJSON
        if let cached = resolvedTargetCache[pointer] {
            target = cached
        } else {
            target = try resolvePointer(pointer)
            resolvedTargetCache[pointer] = target
        }
        if seenResolvedRefs.insert(pointer).inserted {
            resolvedRefs.append(pointer)
        }
        let subtreeDepth = try validate(target, depth: depth, position: .schema)
        validatedSubtreeDepth[pointer] = subtreeDepth
        return subtreeDepth
    }

    private func resolvePointer(_ pointer: String) throws(ElidedJSONSpecError) -> OrderedJSON {
        if pointer == "#" { return root }
        var current = root
        let segments = pointer.dropFirst(2).split(separator: "/", omittingEmptySubsequences: false)
        for segment in segments {
            let key = segment.replacingOccurrences(of: "~1", with: "/").replacingOccurrences(of: "~0", with: "~")
            switch current {
            case .object(let members):
                var found: OrderedJSON?
                for member in members where member.key == key {
                    found = member.value
                    break
                }
                guard let next = found else { throw .unresolvedRef(pointer) }
                current = next
            case .array(let items):
                guard let idx = Int(key), String(idx) == key, items.indices.contains(idx) else {
                    throw .unresolvedRef(pointer)
                }
                current = items[idx]
            case .scalar:
                throw .unresolvedRef(pointer)
            }
        }
        return current
    }
}
