import Foundation

public struct GrammarSafetyLimits: Sendable, Equatable {
    public let maxBytes: Int
    public let maxRules: Int
    public let maxRecursionDepth: Int
    public let maxDFAStates: Int
    public let maxQuantifierBound: Int
    public let compileTimeoutMs: Int

    public init(
        maxBytes: Int = 65_536,
        maxRules: Int = 2_048,
        maxRecursionDepth: Int = 64,
        maxDFAStates: Int = 65_536,
        maxQuantifierBound: Int = 1_024,
        compileTimeoutMs: Int = 2_000
    ) {
        self.maxBytes = max(1, maxBytes)
        self.maxRules = max(1, maxRules)
        self.maxRecursionDepth = max(1, maxRecursionDepth)
        self.maxDFAStates = max(64, maxDFAStates)
        self.maxQuantifierBound = max(1, maxQuantifierBound)
        self.compileTimeoutMs = max(10, compileTimeoutMs)
    }

    public static let standard = GrammarSafetyLimits()

    public static func from(environment: BasaltEnvironment) -> GrammarSafetyLimits {
        GrammarSafetyLimits(
            maxRecursionDepth: environment.grammarMaxDepth,
            maxDFAStates: environment.grammarMaxDFAStates,
            compileTimeoutMs: environment.grammarTimeoutMs
        )
    }
}

public enum GrammarSafetyError: Error, Sendable, Equatable, LocalizedError {
    case emptyGrammar
    case byteLimitExceeded(actual: Int, limit: Int)
    case ruleLimitExceeded(actual: Int, limit: Int)
    case recursionDepthExceeded(depth: Int, limit: Int)
    case dfaStateExplosion(estimated: Int, limit: Int)
    case quantifierBoundExceeded(value: Int, limit: Int)
    case compileTimeoutExceeded(elapsedMs: Int, limitMs: Int)

    public var errorDescription: String? {
        switch self {
        case .emptyGrammar:
            "grammar must not be empty"
        case .byteLimitExceeded(let actual, let limit):
            "grammar size \(actual) bytes exceeds limit \(limit)"
        case .ruleLimitExceeded(let actual, let limit):
            "grammar rule count \(actual) exceeds limit \(limit)"
        case .recursionDepthExceeded(let depth, let limit):
            "grammar recursion/nesting depth \(depth) exceeds limit \(limit)"
        case .dfaStateExplosion(let estimated, let limit):
            "grammar estimated DFA states \(estimated) exceeds limit \(limit)"
        case .quantifierBoundExceeded(let value, let limit):
            "grammar repetition bound \(value) exceeds limit \(limit)"
        case .compileTimeoutExceeded(let elapsedMs, let limitMs):
            "grammar compilation took \(elapsedMs) ms, exceeding timeout \(limitMs) ms"
        }
    }
}

public struct GrammarComplexityReport: Sendable, Equatable {
    public let bytes: Int
    public let ruleCount: Int
    public let maxDepth: Int
    public let estimatedDFAStates: Int
    public let maxQuantifier: Int
}

public enum GrammarSafetyGuard {
    public static func validateGrammarSource(
        kind: String,
        source: String,
        limits: GrammarSafetyLimits = .standard
    ) throws(UnsupportedJSONSchema) -> String {
        do {
            switch kind {
            case "regex": _ = try validateRegex(source, limits: limits)
            case "grammar": _ = try validateGBNF(source, limits: limits)
            default:
                guard !source.isEmpty, source.utf8.count <= limits.maxBytes else {
                    throw GrammarSafetyError.byteLimitExceeded(actual: source.utf8.count, limit: limits.maxBytes)
                }
            }
            return source
        } catch {
            throw UnsupportedJSONSchema(message: error.localizedDescription)
        }
    }

    public static func validateGBNF(
        _ source: String,
        limits: GrammarSafetyLimits = .standard
    ) throws(GrammarSafetyError) -> GrammarComplexityReport {
        let byteCount = source.utf8.count
        guard byteCount > 0 else { throw .emptyGrammar }
        guard byteCount <= limits.maxBytes else {
            throw .byteLimitExceeded(actual: byteCount, limit: limits.maxBytes)
        }
        let rules = parseGBNFRules(source)
        guard !rules.isEmpty else { throw .emptyGrammar }
        guard rules.count <= limits.maxRules else {
            throw .ruleLimitExceeded(actual: rules.count, limit: limits.maxRules)
        }
        let maxQuantifier = maxQuantifierValue(in: source)
        guard maxQuantifier <= limits.maxQuantifierBound else {
            throw .quantifierBoundExceeded(value: maxQuantifier, limit: limits.maxQuantifierBound)
        }
        let parenDepth = maxGroupingDepth(in: source)
        let ruleDepth = maxRuleChainDepth(rules: rules, limit: limits.maxRecursionDepth)
        let depth = max(parenDepth, ruleDepth)
        guard depth <= limits.maxRecursionDepth else {
            throw .recursionDepthExceeded(depth: depth, limit: limits.maxRecursionDepth)
        }
        let estimatedStates = estimateDFAStates(source: source, ruleCount: rules.count, maxQuantifier: maxQuantifier)
        guard estimatedStates <= limits.maxDFAStates else {
            throw .dfaStateExplosion(estimated: estimatedStates, limit: limits.maxDFAStates)
        }
        return GrammarComplexityReport(
            bytes: byteCount,
            ruleCount: rules.count,
            maxDepth: depth,
            estimatedDFAStates: estimatedStates,
            maxQuantifier: maxQuantifier
        )
    }

    public static func validateRegex(
        _ pattern: String,
        limits: GrammarSafetyLimits = .standard
    ) throws(GrammarSafetyError) -> GrammarComplexityReport {
        let byteCount = pattern.utf8.count
        guard byteCount > 0 else { throw .emptyGrammar }
        guard byteCount <= limits.maxBytes else {
            throw .byteLimitExceeded(actual: byteCount, limit: limits.maxBytes)
        }
        let maxQuantifier = maxQuantifierValue(in: pattern)
        guard maxQuantifier <= limits.maxQuantifierBound else {
            throw .quantifierBoundExceeded(value: maxQuantifier, limit: limits.maxQuantifierBound)
        }
        let depth = maxGroupingDepth(in: pattern)
        guard depth <= limits.maxRecursionDepth else {
            throw .recursionDepthExceeded(depth: depth, limit: limits.maxRecursionDepth)
        }
        if hasNestedQuantifier(in: pattern) {
            throw .dfaStateExplosion(estimated: limits.maxDFAStates + 1, limit: limits.maxDFAStates)
        }
        let estimatedStates = estimateDFAStates(source: pattern, ruleCount: 1, maxQuantifier: maxQuantifier)
        guard estimatedStates <= limits.maxDFAStates else {
            throw .dfaStateExplosion(estimated: estimatedStates, limit: limits.maxDFAStates)
        }
        return GrammarComplexityReport(
            bytes: byteCount,
            ruleCount: 1,
            maxDepth: depth,
            estimatedDFAStates: estimatedStates,
            maxQuantifier: maxQuantifier
        )
    }

    public static func enforceCompileTimeout<T>(
        limits: GrammarSafetyLimits = .standard,
        nowMs: () -> Int,
        compile: () throws -> T
    ) throws -> T {
        let started = nowMs()
        let result = try compile()
        let elapsed = max(0, nowMs() - started)
        guard elapsed <= limits.compileTimeoutMs else {
            throw GrammarSafetyError.compileTimeoutExceeded(elapsedMs: elapsed, limitMs: limits.compileTimeoutMs)
        }
        return result
    }
}

extension GrammarSafetyGuard {
    private static func parseGBNFRules(_ source: String) -> [(name: String, refs: [String])] {
        var rules: [(name: String, refs: [String])] = []
        for rawLine in source.split(separator: "\n") {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty, !line.hasPrefix("#"), let range = line.range(of: "::=") else { continue }
            let lhs = line[..<range.lowerBound].trimmingCharacters(in: .whitespaces)
            let rhs = String(line[range.upperBound...])
            rules.append((lhs, extractRuleIdentifiers(from: rhs)))
        }
        return rules
    }

    private static func extractRuleIdentifiers(from rhs: String) -> [String] {
        var ids: [String] = []
        var inQuote = false
        var inClass = false
        var escaped = false
        var current = ""
        for ch in rhs {
            if escaped { escaped = false; continue }
            if ch == "\\" { escaped = true; continue }
            if ch == "\"" && !inClass { inQuote.toggle(); flushIdentifier(&current, into: &ids); continue }
            if inQuote { continue }
            if ch == "[" { inClass = true; flushIdentifier(&current, into: &ids); continue }
            if ch == "]" { inClass = false; continue }
            if inClass { continue }
            if ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_") {
                current.append(ch)
            } else {
                flushIdentifier(&current, into: &ids)
            }
        }
        flushIdentifier(&current, into: &ids)
        return ids
    }

    private static func flushIdentifier(_ current: inout String, into ids: inout [String]) {
        guard !current.isEmpty else { return }
        if current.first?.isLetter == true { ids.append(current) }
        current.removeAll(keepingCapacity: true)
    }

    private static func maxRuleChainDepth(rules: [(name: String, refs: [String])], limit: Int) -> Int {
        var adjacency: [String: [String]] = [:]
        for rule in rules { adjacency[rule.name, default: []].append(contentsOf: rule.refs) }
        var memo: [String: Int] = [:]
        var visiting: Set<String> = []
        var deepest = 0
        func dfs(_ node: String, depth: Int) -> Int {
            if depth > limit { return depth }
            if let cached = memo[node] { return cached }
            guard visiting.insert(node).inserted else { return 1 }
            defer { visiting.remove(node) }
            var best = 1
            for next in adjacency[node] ?? [] where adjacency[next] != nil {
                if next == node { continue }
                let child = 1 + dfs(next, depth: depth + 1)
                if child > best { best = child }
                if best > limit { break }
            }
            memo[node] = best
            return best
        }
        for rule in rules {
            deepest = max(deepest, dfs(rule.name, depth: 1))
            if deepest > limit { return deepest }
        }
        return deepest
    }

    private static func maxGroupingDepth(in source: String) -> Int {
        var depth = 0
        var deepest = 0
        var inQuote = false
        var inClass = false
        var escaped = false
        for ch in source {
            if escaped { escaped = false; continue }
            if ch == "\\" { escaped = true; continue }
            if ch == "\"" && !inClass { inQuote.toggle(); continue }
            if inQuote { continue }
            if ch == "[" { inClass = true; continue }
            if ch == "]" { inClass = false; continue }
            if inClass { continue }
            if ch == "(" { depth += 1; deepest = max(deepest, depth) }
            else if ch == ")" { depth = max(0, depth - 1) }
        }
        return deepest
    }

    private static func maxQuantifierValue(in source: String) -> Int {
        let bytes = Array(source.utf8)
        var best = 0
        var i = 0
        while i < bytes.count {
            if bytes[i] == UInt8(ascii: "{") {
                let start = i + 1
                var end = start
                while end < bytes.count && bytes[end] != UInt8(ascii: "}") && (end - start) < 24 { end += 1 }
                if end < bytes.count && bytes[end] == UInt8(ascii: "}") {
                    let inner = String(decoding: bytes[start ..< end], as: UTF8.self)
                    for part in inner.split(separator: ",") {
                        if let val = Int(part.trimmingCharacters(in: .whitespaces)) {
                            best = max(best, val)
                        }
                    }
                    i = end
                }
            }
            i += 1
        }
        return best
    }

    private static func estimateDFAStates(source: String, ruleCount: Int, maxQuantifier: Int) -> Int {
        var alternations = 0
        var repeats = 0
        for b in source.utf8 {
            if b == UInt8(ascii: "|") { alternations += 1 }
            else if b == UInt8(ascii: "*") || b == UInt8(ascii: "+") || b == UInt8(ascii: "?") { repeats += 1 }
        }
        let base = max(1, ruleCount) * 8 + source.utf8.count
        let branchFactor = alternations * 16 + repeats * 12
        let quantifierCost = maxQuantifier > 0 ? maxQuantifier * max(1, alternations + 1) : 0
        return base + branchFactor + quantifierCost
    }
}

private extension GrammarSafetyGuard {
    struct QuantifierInfo {
        let endIndex: Int
        let repeats: Bool
        let wideOrUnbounded: Bool
    }

    struct GroupQuantifierState {
        var hasAny = false
        var hasWideOrUnbounded = false
    }

    static func scanDigits(from start: Int, in scalars: [UnicodeScalar]) -> (nextIndex: Int, value: Int, count: Int) {
        var i = start
        var value = 0
        var count = 0
        while i < scalars.count, scalars[i].value >= 48, scalars[i].value <= 57 {
            value = min(1_000_000, value * 10 + Int(scalars[i].value - 48))
            count += 1
            i += 1
        }
        return (i, value, count)
    }

    static func classifyQuantifier(at index: Int, in scalars: [UnicodeScalar]) -> QuantifierInfo? {
        guard index < scalars.count else { return nil }
        let scalar = scalars[index]
        if scalar == "*" || scalar == "+" {
            return QuantifierInfo(endIndex: index, repeats: true, wideOrUnbounded: true)
        }
        guard scalar == "{" else { return nil }
        let minScan = scanDigits(from: index + 1, in: scalars)
        guard minScan.count > 0, minScan.nextIndex < scalars.count else { return nil }
        if scalars[minScan.nextIndex] == "}" {
            return QuantifierInfo(endIndex: minScan.nextIndex, repeats: minScan.value > 1, wideOrUnbounded: false)
        }
        guard scalars[minScan.nextIndex] == "," else { return nil }
        let maxScan = scanDigits(from: minScan.nextIndex + 1, in: scalars)
        guard maxScan.nextIndex < scalars.count, scalars[maxScan.nextIndex] == "}" else { return nil }
        let wide = maxScan.count == 0 || (maxScan.value > minScan.value && maxScan.value > 4)
        let repeats = maxScan.count == 0 || maxScan.value > 1
        return QuantifierInfo(endIndex: maxScan.nextIndex, repeats: repeats, wideOrUnbounded: wide)
    }

    static func markCurrentGroup(_ stack: inout [GroupQuantifierState], info: QuantifierInfo) {
        guard !stack.isEmpty else { return }
        let last = stack.count - 1
        stack[last].hasAny = true
        if info.wideOrUnbounded {
            stack[last].hasWideOrUnbounded = true
        }
    }

    static func handleClosingParen(
        at index: Int,
        in scalars: [UnicodeScalar],
        stack: inout [GroupQuantifierState]
    ) -> (nested: Bool, nextIndex: Int) {
        guard let inner = stack.popLast() else {
            return (false, index + 1)
        }
        guard let outer = classifyQuantifier(at: index + 1, in: scalars) else {
            if inner.hasAny, !stack.isEmpty {
                let last = stack.count - 1
                stack[last].hasAny = true
                if inner.hasWideOrUnbounded { stack[last].hasWideOrUnbounded = true }
            }
            return (false, index + 1)
        }
        if (outer.wideOrUnbounded && inner.hasAny) || (outer.repeats && inner.hasWideOrUnbounded) {
            return (true, outer.endIndex + 1)
        }
        markCurrentGroup(&stack, info: outer)
        if inner.hasWideOrUnbounded, !stack.isEmpty {
            stack[stack.count - 1].hasWideOrUnbounded = true
        }
        return (false, outer.endIndex + 1)
    }

    static func hasNestedQuantifier(in source: String) -> Bool {
        let scalars = Array(source.unicodeScalars)
        var escaped = false
        var inCharClass = false
        var stack: [GroupQuantifierState] = []
        var index = 0
        while index < scalars.count {
            let scalar = scalars[index]
            if escaped { escaped = false; index += 1; continue }
            if scalar == "\\" { escaped = true; index += 1; continue }
            if inCharClass { if scalar == "]" { inCharClass = false }; index += 1; continue }
            if scalar == "[" { inCharClass = true; index += 1; continue }
            if scalar == "(" { stack.append(GroupQuantifierState()); index += 1; continue }
            if scalar == ")" {
                let result = handleClosingParen(at: index, in: scalars, stack: &stack)
                if result.nested { return true }
                index = result.nextIndex
                continue
            }
            if let q = classifyQuantifier(at: index, in: scalars) {
                markCurrentGroup(&stack, info: q)
                index = q.endIndex + 1
                continue
            }
            index += 1
        }
        return false
    }
}
