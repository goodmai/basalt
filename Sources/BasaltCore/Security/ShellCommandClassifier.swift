import Foundation

public struct ShellClassificationResult: Sendable, Equatable {
    public let safety: ShellCommandSafety
    public let writesStayWithinWorkspace: Bool
    public let reasons: [String]
}

public enum ShellCommandClassifier: Sendable {
    fileprivate static let readonlyCommands: Set<String> = [
        "ls", "ll", "la", "cat", "head", "tail", "less", "more", "grep", "egrep", "fgrep",
        "rg", "ag", "ack", "fd", "pwd", "echo", "printf", "wc", "uniq", "cut", "tr",
        "paste", "join", "comm", "diff", "cmp", "which", "whereis", "type", "env", "printenv",
        "uname", "whoami", "id", "hostname", "date", "stat", "file", "readlink", "realpath",
        "basename", "dirname", "md5", "md5sum", "shasum", "sha256sum", "jq", "yq", "tree",
        "du", "df", "ps", "uptime", "true", "false", "test", "[", "[[", "seq", "expr", "sleep",
    ]

    fileprivate static let forbiddenCommands: Set<String> = [
        "sudo", "su", "doas", "pkexec", "eval", "exec", "mkfs", "shutdown", "reboot",
        "halt", "poweroff", "launchctl", "kextload", "csrutil",
    ]

    fileprivate static let shellWrappers: Set<String> = [
        "sh", "bash", "zsh", "dash", "ksh", "ash", "fish",
    ]

    fileprivate static let passthroughWrappers: Set<String> = [
        "env", "nohup", "time", "command", "builtin", "nice",
    ]

    fileprivate static let writeCommands: Set<String> = [
        "cp", "mv", "rm", "mkdir", "rmdir", "touch", "tee", "ln", "chmod", "chown",
        "install", "truncate",
    ]

    fileprivate static let sensitivePrefixes: [String] = [
        "/etc", "/system", "/usr", "/bin", "/sbin", "/var/root", "/dev/sd", "/dev/disk",
    ]

    public static func safety(_ command: String) -> ShellCommandSafety {
        classify(command).safety
    }

    public static func classify(
        _ command: String,
        cwd: String? = nil,
        scratchpad: String? = nil,
        maxDepth: Int = 16
    ) -> ShellClassificationResult {
        var state = ClassificationState(cwd: cwd, scratchpad: scratchpad, maxDepth: maxDepth)
        state.evaluateCommandString(command, depth: 0)
        return ShellClassificationResult(
            safety: state.safety,
            writesStayWithinWorkspace: state.writesWithin,
            reasons: state.reasons
        )
    }

    public static func writesStayWithin(
        _ command: String,
        cwd: String,
        scratchpad: String? = nil
    ) -> Bool {
        classify(command, cwd: cwd, scratchpad: scratchpad).writesStayWithinWorkspace
    }

    public static func isGitAllowed(_ args: [String]) -> ShellCommandSafety {
        let stripped = stripGitGlobalFlags(args)
        guard let sub = stripped.first else { return .readonly }
        let rest = Array(stripped.dropFirst())
        return classifyGitSubcommand(sub, args: rest)
    }
}

extension ShellCommandClassifier {
    private static func stripGitGlobalFlags(_ args: [String]) -> [String] {
        var index = 0
        let takesValue: Set<String> = ["-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix"]
        while index < args.count {
            let arg = args[index]
            if takesValue.contains(arg) {
                index += (index + 1 < args.count) ? 2 : 1
                continue
            }
            if arg.hasPrefix("-") {
                index += 1
                continue
            }
            break
        }
        return index < args.count ? Array(args[index...]) : []
    }

    private static func classifyGitSubcommand(_ sub: String, args: [String]) -> ShellCommandSafety {
        let readonlySubs: Set<String> = [
            "status", "log", "diff", "show", "rev-parse", "ls-files", "ls-tree", "cat-file",
            "describe", "blame", "shortlog", "reflog", "grep", "merge-base", "check-ignore",
            "for-each-ref", "name-rev", "whatchanged", "version", "help",
        ]
        if readonlySubs.contains(sub) { return .readonly }
        if let branchOrTag = classifyGitInspectionSub(sub, args: args) { return branchOrTag }
        if isMassDestructiveGit(sub, args: args) { return .massDestructive }
        return .normal
    }

    private static func classifyGitInspectionSub(_ sub: String, args: [String]) -> ShellCommandSafety? {
        switch sub {
        case "branch":
            let mutFlags: Set<String> = ["-d", "-D", "-m", "-M", "-c", "-C"]
            return args.contains(where: mutFlags.contains) ? .normal : .readonly
        case "tag":
            let readFlags: Set<String> = ["-l", "--list"]
            if args.contains("-d") || args.contains("--delete") { return .normal }
            return args.isEmpty || args.contains(where: readFlags.contains) ? .readonly : .normal
        case "remote":
            let mutVerbs: Set<String> = ["add", "remove", "rm", "rename", "set-url", "prune"]
            return args.contains(where: mutVerbs.contains) ? .normal : .readonly
        case "config":
            let readFlags: Set<String> = ["--get", "--get-all", "--list", "-l"]
            return args.contains(where: readFlags.contains) ? .readonly : .normal
        case "stash", "worktree":
            return classifyGitViewSub(sub, args: args)
        default:
            return nil
        }
    }

    private static func classifyGitViewSub(_ sub: String, args: [String]) -> ShellCommandSafety {
        let first = args.first
        if sub == "stash" { return (first == "list" || first == "show") ? .readonly : .normal }
        return first == "list" ? .readonly : .normal
    }

    private static func isMassDestructiveGit(_ sub: String, args: [String]) -> Bool {
        if sub == "reset" { return args.contains("--hard") }
        if sub == "clean" { return args.contains { $0.hasPrefix("-") && $0.contains("f") } }
        if sub == "push" {
            let forceFlags: Set<String> = ["-f", "--force", "--force-with-lease"]
            return args.contains(where: forceFlags.contains)
        }
        return sub == "filter-branch"
    }
}

extension ShellCommandClassifier {
    fileprivate struct ClassificationState {
        var safety: ShellCommandSafety = .readonly
        var currentDir: String?
        let cwdRoot: String?
        let scratchRoot: String?
        var writesWithin = true
        var reasons: [String] = []
        let maxDepth: Int

        init(cwd: String?, scratchpad: String?, maxDepth: Int) {
            let root = cwd.map { Self.normalizePath($0, relativeTo: nil) }
            self.cwdRoot = root
            self.currentDir = root
            self.scratchRoot = scratchpad.map { Self.normalizePath($0, relativeTo: root) }
            self.maxDepth = maxDepth
        }

        mutating func raise(_ level: ShellCommandSafety, reason: String) {
            if level > safety { safety = level }
            if !reasons.contains(reason) { reasons.append(reason) }
        }

        mutating func evaluateCommandString(_ command: String, depth: Int) {
            guard depth <= maxDepth else {
                raise(.forbidden, reason: "shell nesting depth exceeded")
                writesWithin = false
                return
            }
            if command.contains(":(){") {
                raise(.forbidden, reason: "fork bomb pattern")
                writesWithin = false
                return
            }
            let parsed = ShellCommandParser.parse(command)
            if parsed.hasParseError {
                raise(.forbidden, reason: "unterminated or malformed shell syntax")
                writesWithin = false
            }
            if let node = parsed.node {
                evaluateNode(node, depth: depth)
            }
        }

        mutating func evaluateNode(_ node: ShellCommandNode, depth: Int) {
            switch node {
            case .simple(let simple):
                evaluateSimple(simple, depth: depth)
            case .pipeline(let stages):
                evaluatePipeline(stages, depth: depth)
            case .sequence(let nodes):
                for item in nodes { evaluateNode(item, depth: depth) }
            case .subshell(let inner), .group(let inner):
                evaluateNode(inner, depth: depth)
            }
        }

        private mutating func evaluatePipeline(_ stages: [ShellCommandNode], depth: Int) {
            var hasRemoteFetch = false
            for (index, stage) in stages.enumerated() {
                evaluateNode(stage, depth: depth)
                if case .simple(let simple) = stage, let cmd = simple.words.first?.literal {
                    let base = Self.commandBasename(cmd)
                    if base == "curl" || base == "wget" { hasRemoteFetch = true }
                    if index > 0 && (ShellCommandClassifier.shellWrappers.contains(base) || base == "eval") {
                        if hasRemoteFetch {
                            raise(.forbidden, reason: "piped remote script execution")
                        } else {
                            raise(.normal, reason: "piped shell execution \(base)")
                        }
                    }
                }
            }
        }
    }
}

extension ShellCommandClassifier.ClassificationState {
    private mutating func evaluateSimple(_ simple: ShellSimpleCommand, depth: Int) {
        for assignment in simple.assignments {
            for sub in assignment.value.substitutions {
                evaluateCommandString(sub, depth: depth + 1)
            }
        }
        for word in simple.words {
            for sub in word.substitutions {
                evaluateCommandString(sub, depth: depth + 1)
            }
        }
        for redirect in simple.redirects {
            for sub in redirect.target.substitutions {
                evaluateCommandString(sub, depth: depth + 1)
            }
            if redirect.isFileWrite {
                checkWriteTarget(redirect.target)
                raise(.normal, reason: "output redirect to \(redirect.target.raw)")
            }
        }
        guard !simple.words.isEmpty else { return }
        let baseCmd = Self.commandBasename(simple.words[0].literal)
        if ShellCommandClassifier.shellWrappers.contains(baseCmd) || baseCmd == "eval" {
            for redirect in simple.redirects where redirect.kind == .heredoc || redirect.kind == .read {
                raise(.normal, reason: "shell reading script from redirect \(redirect.target.raw)")
                if !redirect.target.literal.isEmpty {
                    evaluateCommandString(redirect.target.literal, depth: depth + 1)
                }
            }
        }
        evaluateCommandWords(simple.words, depth: depth)
    }

    private mutating func evaluateCommandWords(_ words: [ShellWord], depth: Int) {
        let cmdName = Self.commandBasename(words[0].literal)
        let args = Array(words.dropFirst())
        let argLiterals = args.map(\.literal)

        if words[0].hasDynamicExpansion {
            raise(.forbidden, reason: "dynamic command name")
            writesWithin = false
            return
        }
        if cmdName == "cd" {
            updateWorkingDirectory(args.first)
            return
        }
        if ShellCommandClassifier.forbiddenCommands.contains(cmdName) || cmdName.hasPrefix("mkfs") {
            raise(.forbidden, reason: "forbidden command \(cmdName)")
            return
        }
        if ShellCommandClassifier.shellWrappers.contains(cmdName) {
            evaluateShellWrapper(cmdName, args: args, depth: depth)
            return
        }
        if ShellCommandClassifier.passthroughWrappers.contains(cmdName) {
            evaluatePassthrough(cmdName, args: args, depth: depth)
            return
        }
        if cmdName == "git" {
            let gitLevel = ShellCommandClassifier.isGitAllowed(argLiterals)
            if gitLevel != .readonly { raise(gitLevel, reason: "git \(argLiterals.first ?? "")") }
            return
        }
        classifyBuiltinOrExternal(cmdName, args: args, argLiterals: argLiterals, depth: depth)
    }

    private mutating func evaluateShellWrapper(_ shell: String, args: [ShellWord], depth: Int) {
        if let flagIdx = args.firstIndex(where: {
            let l = $0.literal
            return l == "-c" || (l.hasPrefix("-") && !l.hasPrefix("--") && l.dropFirst().contains("c"))
        }) {
            var scriptIdx = flagIdx + 1
            if scriptIdx < args.count && args[scriptIdx].literal == "--" {
                scriptIdx += 1
            }
            if scriptIdx < args.count {
                let script = args[scriptIdx]
                if script.hasDynamicExpansion {
                    raise(.forbidden, reason: "dynamic \(shell) -c script")
                    writesWithin = false
                }
                if !script.literal.isEmpty {
                    evaluateCommandString(script.literal, depth: depth + 1)
                }
                return
            }
        }
        raise(.normal, reason: "subshell invocation \(shell)")
    }

    private static func passthroughFlagTakesValue(wrapper: String, flag: String) -> Bool {
        let envFlags = ["-u", "-C", "-P", "--unset", "--chdir"]
        let niceFlags = ["-n", "--adjustment"]
        return (wrapper == "env" && envFlags.contains(flag))
            || (wrapper == "nice" && niceFlags.contains(flag))
    }

    private mutating func evaluatePassthrough(_ wrapper: String, args: [ShellWord], depth: Int) {
        var idx = 0
        while idx < args.count {
            let lit = args[idx].literal
            if wrapper == "env" && lit.contains("=") && !lit.hasPrefix("-") { idx += 1; continue }
            if lit == "--" { idx += 1; break }
            if wrapper == "env", evaluateEnvSplitString(args: args, index: idx, depth: depth) {
                return
            }
            if lit.hasPrefix("-") {
                idx += (Self.passthroughFlagTakesValue(wrapper: wrapper, flag: lit) && idx + 1 < args.count) ? 2 : 1
                continue
            }
            break
        }
        guard idx < args.count else { return }
        evaluateCommandWords(Array(args[idx...]), depth: depth)
    }

    private mutating func evaluateEnvSplitString(args: [ShellWord], index idx: Int, depth: Int) -> Bool {
        if let inlineSplit = Self.envSplitStringInline(args[idx].literal) {
            if args[idx].hasDynamicExpansion {
                raise(.forbidden, reason: "dynamic env -S script")
                writesWithin = false
            }
            if !inlineSplit.isEmpty { evaluateCommandString(inlineSplit, depth: depth + 1) }
            return true
        }
        let lit = args[idx].literal
        guard (lit == "-S" || lit == "--split-string"), idx + 1 < args.count else { return false }
        let target = args[idx + 1]
        if target.hasDynamicExpansion {
            raise(.forbidden, reason: "dynamic env -S script")
            writesWithin = false
        }
        if !target.literal.isEmpty { evaluateCommandString(target.literal, depth: depth + 1) }
        return true
    }

    private static func envSplitStringInline(_ literal: String) -> String? {
        if literal.hasPrefix("--split-string=") {
            return String(literal.dropFirst("--split-string=".count))
        }
        if literal.hasPrefix("-S") && literal.count > 2 {
            return String(literal.dropFirst(2))
        }
        return nil
    }
}

extension ShellCommandClassifier.ClassificationState {
    private mutating func classifyBuiltinOrExternal(
        _ cmdName: String,
        args: [ShellWord],
        argLiterals: [String],
        depth: Int
    ) {
        switch cmdName {
        case "rm": classifyRM(args: args, argLiterals: argLiterals)
        case "dd": classifyDD(args: args)
        case "find": classifyFind(args: args, argLiterals: argLiterals, depth: depth)
        case "sed":
            let inPlace = argLiterals.contains { $0 == "-i" || $0.hasPrefix("-i") || $0 == "--in-place" }
            let writeTargets = argLiterals.flatMap { ShellCommandClassifier.sedWriteTargets(in: $0) }
            if inPlace || !writeTargets.isEmpty {
                raise(.normal, reason: inPlace ? "in-place sed" : "sed write command")
                checkFileArgs(ShellCommandClassifier.sedFileArgs(from: args))
                for path in writeTargets {
                    checkWriteTarget(ShellWord(raw: path, literal: path, hasDynamicExpansion: false, isQuoted: false, substitutions: []))
                }
            }
        case "awk":
            if argLiterals.joined(separator: " ").contains("system(") {
                raise(.forbidden, reason: "awk system() execution")
            }
        default:
            if ShellCommandClassifier.writeCommands.contains(cmdName) {
                classifyWriteCommand(cmdName, args: args, argLiterals: argLiterals)
            } else if !ShellCommandClassifier.readonlyCommands.contains(cmdName) {
                raise(.normal, reason: "command \(cmdName)")
            }
        }
    }

    private mutating func classifyWriteCommand(_ cmdName: String, args: [ShellWord], argLiterals: [String]) {
        raise(.normal, reason: "write command \(cmdName)")
        let fileArgs = args.filter { !$0.literal.hasPrefix("-") }
        switch cmdName {
        case "chmod", "chown":
            if argLiterals.contains("-R") { raise(.massDestructive, reason: "recursive \(cmdName)") }
            checkFileArgs(fileArgs.dropFirst())
        case "truncate":
            if argLiterals.contains("0") { raise(.massDestructive, reason: "truncate to zero") }
            checkFileArgs(fileArgs)
        case "cp", "ln", "install":
            if let tIdx = args.firstIndex(where: { $0.literal == "-t" || $0.literal == "--target-directory" }),
               tIdx + 1 < args.count {
                checkWriteTarget(args[tIdx + 1])
            } else if let targetEq = argLiterals.first(where: { $0.hasPrefix("--target-directory=") }) {
                let path = String(targetEq.dropFirst("--target-directory=".count))
                checkWriteTarget(ShellWord(raw: path, literal: path, hasDynamicExpansion: false, isQuoted: false, substitutions: []))
            } else if let dest = fileArgs.last {
                checkWriteTarget(dest)
            }
        default:
            checkFileArgs(fileArgs)
        }
    }
}

extension ShellCommandClassifier.ClassificationState {
    private mutating func classifyRM(args: [ShellWord], argLiterals: [String]) {
        let flags = argLiterals.filter { $0.hasPrefix("-") }
        let targets = args.filter { !$0.literal.hasPrefix("-") }
        let recursive = flags.contains { $0.contains("r") || $0.contains("R") || $0 == "--recursive" }
        let forced = flags.contains { $0.contains("f") || $0 == "--force" }
        for target in targets {
            checkWriteTarget(target)
            let lit = target.literal
            let raw = target.raw
            if lit == "/" || lit == "/*" || lit == "~" || lit == "~/" || raw == "$HOME" || raw == "${HOME}" {
                raise(.forbidden, reason: "rm targeting root or home")
                return
            }
        }
        if recursive && forced {
            raise(.massDestructive, reason: "recursive forced rm")
        } else {
            raise(.normal, reason: "rm")
        }
    }

    private mutating func classifyDD(args: [ShellWord]) {
        for arg in args {
            if arg.literal.hasPrefix("of=") {
                let targetRaw = String(arg.literal.dropFirst(3))
                let word = ShellWord(raw: targetRaw, literal: targetRaw, hasDynamicExpansion: arg.hasDynamicExpansion, isQuoted: arg.isQuoted, substitutions: [])
                checkWriteTarget(word)
                if targetRaw.hasPrefix("/dev/") && targetRaw != "/dev/null" {
                    raise(.forbidden, reason: "dd writing to device \(targetRaw)")
                    return
                }
            }
        }
        raise(.normal, reason: "dd")
    }

    private mutating func classifyFind(args: [ShellWord], argLiterals: [String], depth: Int) {
        if argLiterals.contains("-delete") {
            raise(.massDestructive, reason: "find -delete")
            writesWithin = false
            return
        }
        for idx in argLiterals.indices where ["-exec", "-execdir", "-ok", "-okdir"].contains(argLiterals[idx]) {
            if idx + 1 < args.count {
                let tail = args[(idx + 1)...].prefix { $0.literal != ";" && $0.literal != "+" }
                if !tail.isEmpty {
                    evaluateCommandWords(Array(tail), depth: depth + 1)
                }
            }
        }
    }

    private mutating func updateWorkingDirectory(_ target: ShellWord?) {
        guard let cwdRoot else { return }
        guard let target else { currentDir = cwdRoot; return }
        if target.hasDynamicExpansion || target.literal == "-" || target.literal.isEmpty {
            currentDir = nil
            return
        }
        currentDir = Self.normalizePath(target.literal, relativeTo: currentDir ?? cwdRoot)
    }

    private mutating func checkFileArgs(_ targets: some Sequence<ShellWord>) {
        for target in targets {
            checkWriteTarget(target)
        }
    }

    private mutating func checkWriteTarget(_ target: ShellWord) {
        if target.literal == "/dev/null" { return }
        if target.hasDynamicExpansion || target.literal.isEmpty {
            writesWithin = false
            if target.raw.contains("$HOME") || target.raw.contains("~") {
                raise(.normal, reason: "dynamic write target \(target.raw)")
            }
            return
        }
        let resolved = Self.normalizePath(target.literal, relativeTo: currentDir ?? cwdRoot)
        let lower = resolved.lowercased()
        if ShellCommandClassifier.sensitivePrefixes.contains(where: { lower == $0 || lower.hasPrefix($0 + "/") }) {
            raise(.forbidden, reason: "write to protected system path \(resolved)")
        }
        guard let cwdRoot else { return }
        let insideCWD = Self.path(resolved, isInside: cwdRoot)
        let insideScratch = scratchRoot.map { Self.path(resolved, isInside: $0) } ?? false
        if currentDir == nil || (!insideCWD && !insideScratch) {
            writesWithin = false
        }
    }

    private static func commandBasename(_ raw: String) -> String {
        guard !raw.isEmpty else { return "" }
        return (raw as NSString).lastPathComponent
    }

    private static func normalizePath(_ path: String, relativeTo base: String?) -> String {
        let joined: String
        if path.hasPrefix("/") {
            joined = path
        } else if path == "~" || path.hasPrefix("~/") {
            joined = "/__home__" + String(path.dropFirst(1))
        } else if let base {
            joined = base.hasSuffix("/") ? base + path : base + "/" + path
        } else {
            joined = "/" + path
        }
        var parts: [Substring] = []
        for component in joined.split(separator: "/", omittingEmptySubsequences: true) {
            if component == "." { continue }
            if component == ".." {
                if !parts.isEmpty { parts.removeLast() }
            } else {
                parts.append(component)
            }
        }
        return "/" + parts.joined(separator: "/")
    }

    private static func path(_ candidate: String, isInside root: String) -> Bool {
        candidate == root || candidate.hasPrefix(root == "/" ? "/" : root + "/")
    }
}

extension ShellCommandClassifier {
    fileprivate static func sedFileArgs(from args: [ShellWord]) -> [ShellWord] {
        var result: [ShellWord] = []
        var skipEmptyBackupExt = false
        for word in args {
            let lit = word.literal
            if skipEmptyBackupExt {
                skipEmptyBackupExt = false
                if lit.isEmpty { continue }
            }
            if lit == "-i" || lit == "--in-place" {
                skipEmptyBackupExt = true
                continue
            }
            if !lit.hasPrefix("-") {
                result.append(word)
            }
        }
        return result
    }

    fileprivate static func sedWriteTargets(in script: String) -> [String] {
        var targets: [String] = []
        for rawPart in script.split(whereSeparator: { $0 == ";" || $0 == "\n" }) {
            let part = rawPart.trimmingCharacters(in: .whitespaces)
            guard !part.isEmpty else { continue }
            if let first = part.first, first == "w" || first == "W" {
                let target = part.dropFirst().trimmingCharacters(in: .whitespaces)
                if !target.isEmpty { targets.append(target) }
                continue
            }
            if part.hasPrefix("s"), let delim = part.dropFirst().first,
               let flags = part.split(separator: delim, omittingEmptySubsequences: false).last,
               let wIdx = flags.firstIndex(where: { $0 == "w" || $0 == "W" }) {
                let target = flags[flags.index(after: wIdx)...].trimmingCharacters(in: .whitespaces)
                if !target.isEmpty { targets.append(target) }
            }
        }
        return targets
    }
}
