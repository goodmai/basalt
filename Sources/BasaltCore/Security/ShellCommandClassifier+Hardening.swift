import Foundation

extension ShellCommandClassifier.ClassificationState {
    static func isControlKeywordPrefix(_ cmdName: String) -> Bool {
        ["!", "if", "then", "else", "elif", "do", "while", "until"].contains(cmdName)
    }

    mutating func evaluateAfterControlKeyword(_ args: [ShellWord], depth: Int) {
        guard depth <= maxDepth else {
            raise(.forbidden, reason: "shell nesting depth exceeded")
            writesWithin = false
            return
        }
        var idx = 0
        while idx < args.count && Self.isAssignmentWord(args[idx]) {
            idx += 1
        }
        guard idx < args.count else { return }
        evaluateCommandWords(Array(args[idx...]), depth: depth + 1)
    }

    private static func isAssignmentWord(_ word: ShellWord) -> Bool {
        guard let eqIndex = word.raw.firstIndex(of: "="), eqIndex != word.raw.startIndex else {
            return false
        }
        let lhs = word.raw[..<eqIndex]
        let nameSlice = lhs.hasSuffix("+") ? lhs.dropLast() : lhs
        guard let first = nameSlice.first, first.isASCII, first.isLetter || first == "_" else {
            return false
        }
        return nameSlice.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "_") }
    }

    mutating func evaluateRedirectSubstitutions(_ redirect: ShellRedirect, depth: Int) {
        for sub in redirect.target.substitutions {
            evaluateCommandString(sub, depth: depth + 1)
        }
        if let heredocID = redirect.heredocID, let captured = activeHeredocs[heredocID] {
            for sub in captured.substitutions {
                evaluateCommandString(sub, depth: depth + 1)
            }
        }
    }

    mutating func evaluateShellRedirectInputs(_ redirects: [ShellRedirect], depth: Int) {
        for redirect in redirects where redirect.kind == .heredoc || redirect.kind == .read {
            raise(.normal, reason: "shell reading script from redirect \(redirect.target.raw)")
            if let heredocID = redirect.heredocID, let captured = activeHeredocs[heredocID] {
                if !captured.body.isEmpty {
                    evaluateCommandString(captured.body, depth: depth + 1)
                }
            } else if !redirect.target.literal.isEmpty {
                evaluateCommandString(redirect.target.literal, depth: depth + 1)
            }
        }
    }

    mutating func consumeEnvChdirFlag(args: [ShellWord], index idx: Int) -> Int? {
        let word = args[idx]
        let lit = word.literal
        if lit == "-C" || lit == "--chdir" {
            if idx + 1 < args.count {
                updateWorkingDirectory(args[idx + 1])
                return 2
            }
            currentDir = nil
            return 1
        }
        if lit.hasPrefix("--chdir=") {
            let dir = String(lit.dropFirst("--chdir=".count))
            updateWorkingDirectory(ShellWord(
                raw: dir, literal: dir, hasDynamicExpansion: word.hasDynamicExpansion,
                isQuoted: word.isQuoted, substitutions: []
            ))
            return 1
        }
        if lit.hasPrefix("-C") && lit.count > 2 {
            let dir = String(lit.dropFirst(2))
            updateWorkingDirectory(ShellWord(
                raw: dir, literal: dir, hasDynamicExpansion: word.hasDynamicExpansion,
                isQuoted: word.isQuoted, substitutions: []
            ))
            return 1
        }
        return nil
    }

    static func envSplitStringInline(_ literal: String) -> String? {
        if literal.hasPrefix("--split-string=") {
            return String(literal.dropFirst("--split-string=".count))
        }
        guard literal.hasPrefix("-"), !literal.hasPrefix("--"), literal.count > 2 else {
            return nil
        }
        let body = literal.dropFirst()
        guard let sIdx = body.firstIndex(of: "S") else { return nil }
        let after = body.index(after: sIdx)
        return after < body.endIndex ? String(body[after...]) : nil
    }

    static func isEnvSplitStringFlag(_ literal: String) -> Bool {
        if literal == "-S" || literal == "--split-string" { return true }
        guard literal.hasPrefix("-"), !literal.hasPrefix("--") else { return false }
        let body = literal.dropFirst()
        return body.last == "S"
    }

    static func attachedTargetDirectory(in argLiterals: [String]) -> String? {
        for lit in argLiterals {
            if lit.hasPrefix("--target-directory=") {
                return String(lit.dropFirst("--target-directory=".count))
            }
            if lit.hasPrefix("-t") && lit.count > 2 {
                return String(lit.dropFirst(2))
            }
        }
        return nil
    }
}

extension ShellCommandClassifier.ClassificationState {
    mutating func classifyAWK(argLiterals: [String]) {
        let program = argLiterals.joined(separator: " ")
        if Self.awkHasSystemCall(program) {
            raise(.forbidden, reason: "awk system() execution")
            writesWithin = false
            return
        }
        if Self.awkHasCommandPipe(program) {
            raise(.forbidden, reason: "awk command pipe execution")
            writesWithin = false
            return
        }
        let targets = Self.awkWriteTargets(in: program)
        if !targets.isEmpty {
            raise(.normal, reason: "awk file write redirect")
            for target in targets {
                checkWriteTarget(ShellWord(
                    raw: target, literal: target, hasDynamicExpansion: target.isEmpty,
                    isQuoted: false, substitutions: []
                ))
            }
        }
    }

    private static func awkHasSystemCall(_ program: String) -> Bool {
        let chars = Array(program)
        let keyword = Array("system")
        var idx = 0
        while idx + keyword.count <= chars.count {
            if chars[idx] == "\"" {
                idx = skipAWKDoubleQuoted(chars, from: idx)
                continue
            }
            if Array(chars[idx ..< (idx + keyword.count)]) == keyword {
                let prevOK = idx == 0 || !(chars[idx - 1].isLetter || chars[idx - 1].isNumber || chars[idx - 1] == "_")
                var scan = idx + keyword.count
                while scan < chars.count && (chars[scan] == " " || chars[scan] == "\t") { scan += 1 }
                if prevOK && scan < chars.count && chars[scan] == "(" { return true }
            }
            idx += 1
        }
        return false
    }

    private static func awkHasCommandPipe(_ program: String) -> Bool {
        let chars = Array(program)
        var idx = 0
        while idx < chars.count {
            if chars[idx] == "\"" {
                idx = skipAWKDoubleQuoted(chars, from: idx)
                continue
            }
            if chars[idx] == "|" {
                if idx + 1 < chars.count && chars[idx + 1] == "|" {
                    idx += 2
                    continue
                }
                return true
            }
            idx += 1
        }
        return false
    }

    private static func awkWriteTargets(in program: String) -> [String] {
        let chars = Array(program)
        var targets: [String] = []
        var idx = 0
        while idx < chars.count {
            if chars[idx] == "\"" {
                idx = skipAWKDoubleQuoted(chars, from: idx)
                continue
            }
            if chars[idx] == ">" {
                let isAppend = idx + 1 < chars.count && chars[idx + 1] == ">"
                if !isAppend && idx + 1 < chars.count && chars[idx + 1] == "=" {
                    idx += 2
                    continue
                }
                var scan = idx + (isAppend ? 2 : 1)
                while scan < chars.count && (chars[scan] == " " || chars[scan] == "\t") { scan += 1 }
                if scan < chars.count && chars[scan] == "\"" {
                    let end = skipAWKDoubleQuoted(chars, from: scan)
                    let innerStart = scan + 1
                    let innerEnd = max(innerStart, end - 1)
                    targets.append(String(chars[innerStart ..< innerEnd]))
                    idx = end
                    continue
                }
                if isAppend {
                    targets.append("")
                    idx = scan
                    continue
                }
            }
            idx += 1
        }
        return targets
    }

    private static func skipAWKDoubleQuoted(_ chars: [Character], from start: Int) -> Int {
        var idx = start + 1
        while idx < chars.count {
            if chars[idx] == "\\" {
                idx += 2
                continue
            }
            if chars[idx] == "\"" { return idx + 1 }
            idx += 1
        }
        return chars.count
    }
}

extension ShellCommandClassifier {
    static func stripSedAddressPrefix(_ part: String) -> String {
        let chars = Array(part)
        var idx = 0
        while idx < chars.count {
            let ch = chars[idx]
            if ch.isNumber || ch == "$" || ch == "," || ch == "!" || ch == " " || ch == "\t" {
                idx += 1
                continue
            }
            if ch == "/" {
                idx += 1
                while idx < chars.count {
                    if chars[idx] == "\\" { idx += 2; continue }
                    if chars[idx] == "/" { idx += 1; break }
                    idx += 1
                }
                continue
            }
            break
        }
        return String(chars[idx...])
    }
}
